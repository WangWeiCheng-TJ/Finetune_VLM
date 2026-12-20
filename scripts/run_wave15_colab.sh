#!/usr/bin/env bash
# Wave 15 on one headless Colab L4 session (O11, O8, O23 InfoNCE-only, O21 MLP 2-stage, O6 15 epochs).
#
#     bash scripts/run_wave15_colab.sh
#
# Steps run in order; each one's output is downloaded as soon as it finishes and unpacked into results/, the archive
# is kept in dist/colab_out/. A step whose dist/colab_out/wave15/done/<name> marker exists is skipped, so a rerun
# after a fatal error resumes on a fresh VM. A failed step (non-zero exit) is recorded in wave15/status.tsv, its
# partial output is still downloaded, and the next step runs. Fatal (stop everything): no L4, setup failure, the VM
# going away. The session is stopped on exit in every case.
#
# Transfers go through `colab upload` / `colab download` in chunks (a single 45 MB upload times out), each chunk
# retried, every reassembled file checked by SHA256.
set -uo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=$REPO/dist/colab_out
W=$OUT/wave15
LOG=$OUT/wave15_master.log
SESSION=${SESSION:-w15l4}
GPU=L4
EXPECT_GPU="NVIDIA L4"
UP_CHUNK=${UP_CHUNK:-1000000}      # bytes per upload chunk (2 MB already times out)
UP_PAR=${UP_PAR:-2}                # parallel chunk uploads
DOWN_CHUNK=${DOWN_CHUNK:-20000000} # bytes per download chunk (~1.7 MB/s down)
POLL_S=${POLL_S:-60}
PYTHON=${PYTHON:-python3}
CODE=/content/finetune_vlm
RUNS=/content/fvlm/runs

mkdir -p "$W"/{done,vm,tmp,logs}
exec > >(tee -a "$LOG") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

# ------------------------------------------------------------------ VM helpers

# Python run in the kernel: env CMD is a bash command line, run from $CODE (or /content) with output streamed; exits rc.
cat > "$W/vm/sh.py" <<'EOF'
import os, subprocess
cwd = "/content/finetune_vlm" if os.path.isdir("/content/finetune_vlm") else "/content"
p = subprocess.Popen(os.environ["CMD"], shell=True, executable="/bin/bash", cwd=cwd,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
print("__RC__", rc, flush=True)
raise SystemExit(rc)
EOF

# Detached job: env JOB (name), CMD; survives a dropped exec connection. Writes /content/jobs/JOB.{log,rc}.
cat > "$W/vm/launch.py" <<'EOF'
import os, subprocess
from pathlib import Path
jobs = Path("/content/jobs"); jobs.mkdir(exist_ok=True)
job = os.environ["JOB"]
pidf = jobs / (job + ".pid")
if pidf.exists():  # a retried launch must not start the job twice
    try:
        os.kill(int(pidf.read_text()), 0)
        print("ALREADY_RUNNING", job, flush=True)
        raise SystemExit(0)
    except ProcessLookupError:
        pass
for suf in (".log", ".rc"):
    (jobs / (job + suf)).unlink(missing_ok=True)
script = f"cd /content/finetune_vlm && ( {os.environ['CMD']} ) > {jobs}/{job}.log 2>&1; echo $? > {jobs}/{job}.rc"
proc = subprocess.Popen(["bash", "-c", script], start_new_session=True, stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
pidf.write_text(str(proc.pid))
print("LAUNCHED", job, flush=True)
EOF

# Poll: env JOB, OFF (byte offset); prints the new log bytes then "__POLL__ <new offset> <rc or ->".
cat > "$W/vm/poll.py" <<'EOF'
import os
from pathlib import Path
job, off = os.environ["JOB"], int(os.environ["OFF"])
logp, rcp = Path(f"/content/jobs/{job}.log"), Path(f"/content/jobs/{job}.rc")
rc = rcp.read_text().strip() if rcp.exists() else "-"
data = b""
if logp.exists():
    with open(logp, "rb") as fh:
        fh.seek(off); data = fh.read()
txt = data.decode("utf-8", "replace").replace("\r", "\n")
print("\n".join(l for l in txt.split("\n") if l.strip()), flush=True)
print("__POLL__", off + len(data), rc, flush=True)
EOF

# Setup: GPU check first, then bundle, requirements, /content/results -> $CODE/results (MMAD cache: detached job).
cat > "$W/vm/setup.py" <<'EOF'
import json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
CODE = Path("/content/finetune_vlm")
name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                      text=True).stdout.strip()
print("GPU_NAME", repr(name), flush=True)
if name != os.environ["EXPECT_GPU"]:
    print("__GPU_MISMATCH__", flush=True)
    raise SystemExit(3)
if CODE.exists():
    shutil.rmtree(CODE)
with zipfile.ZipFile("/content/bundle.zip") as zf:
    zf.extractall(CODE)
bm = json.loads((CODE / "bundle_manifest.json").read_text(encoding="utf-8"))
print("BUNDLE", bm["git_commit"], "dirty" if bm["git_dirty"] else "clean", len(bm["files"]), "files", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(CODE / "requirements.txt")], check=True)
sys.path.insert(0, str(CODE))
from colab.colab_runner import verify_bundle
verify_bundle(CODE)
import torch
p = torch.cuda.get_device_properties(0)
print(p.name, f"capability {p.major}.{p.minor}", f"{p.total_memory / 2**30:.1f} GB", "torch", torch.__version__, flush=True)
assert p.name == os.environ["EXPECT_GPU"], p.name
(CODE / "results").mkdir(exist_ok=True)
link = Path("/content/results")  # native_swap_*.json name their run dirs as /content/results/<session>/<run>
if link.is_symlink() or link.exists():
    assert link.is_symlink() and link.resolve() == (CODE / "results").resolve(), "/content/results exists"
else:
    link.symlink_to(CODE / "results")
print("SETUP_OK", bm["git_commit"], flush=True)
EOF

# vm_sh CMD: the "__RC__ n" line sh.py prints is the result; the CLI's websocket sometimes drops (hangs or errors
# after the command finished), so without that line the call is retried (every CMD passed here is idempotent).
vm_sh() {
  local k rc tmp
  tmp=$(mktemp)
  for k in 1 2 3 4 5; do
    timeout "${VM_SH_TIMEOUT:-900}" colab exec -s "$SESSION" -f "$W/vm/sh.py" --timeout 600 --env "CMD=$1" > "$tmp" 2>&1
    rc=$(awk '/^__RC__/{print $2}' "$tmp" | tail -1)
    if [[ -n $rc ]]; then grep -v '^__RC__' "$tmp"; rm -f "$tmp"; return "$rc"; fi
    echo "[$(date '+%F %T')] vm_sh got no result (attempt $k): $(tail -c 300 "$tmp" | tr -d '\r' | tail -2)" >&2
    colab sessions 2>/dev/null | grep -q "^\[$SESSION\]" || { rm -f "$tmp"; fatal "session $SESSION lost"; }
    sleep 15
  done
  rm -f "$tmp"; return 1
}

session_alive() { colab status -s "$SESSION" >/dev/null 2>&1; }

fatal() {
  log "FATAL: $*"
  echo -e "FATAL\t$*" >> "$W/status.tsv"
  exit 2
}

ENDPOINT=""
cleanup() {
  keepalive_stop
  log "stopping session $SESSION ${ENDPOINT}"
  colab stop -s "$SESSION" || true
  [[ -n $ENDPOINT ]] && { colab stop -s "$ENDPOINT" || true; }  # in case the CLI dropped its local record
  log "status:"; cat "$W/status.tsv" 2>/dev/null
}
trap cleanup EXIT

retry() {  # retry N cmd...
  local n=$1 i; shift
  for ((i = 1; i <= n; i++)); do
    "$@" && return 0
    log "attempt $i/$n failed: $*"; sleep 10
  done
  return 1
}

up_chunk() {  # SESSION LOCAL REMOTE; one chunk, retried
  local i
  for i in 1 2 3 4 5 6 7 8; do
    timeout 120 colab upload -s "$1" "$2" "$3" >/dev/null 2>&1 && { [[ $2 =~ part[0-9]*[05]0$ ]] && echo "  uploaded ${2##*/}"; return 0; }
    sleep 5
  done
  echo "  chunk failed: $2"; return 1
}
export -f up_chunk

# Colab reclaims a VM whose kernel sees no execution for ~25 min, and `colab upload` does not touch the kernel:
# a background no-op exec every KEEPALIVE_S seconds keeps it alive during long uploads.
KEEPALIVE_S=${KEEPALIVE_S:-180}
keepalive_start() {
  ( while true; do
      sleep "$KEEPALIVE_S"
      timeout 150 colab exec -s "$SESSION" -f "$W/vm/sh.py" --timeout 60 --env "CMD=true" >/dev/null 2>&1
    done ) &
  KEEPALIVE_PID=$!
}
keepalive_stop() { [[ -n ${KEEPALIVE_PID:-} ]] && { kill "$KEEPALIVE_PID" 2>/dev/null; wait "$KEEPALIVE_PID" 2>/dev/null; }; KEEPALIVE_PID=""; }

# upload LOCAL REMOTE: ~1 MB chunks (larger ones hit the CLI's 30 s write timeout on this uplink), UP_PAR in parallel,
# chunks already on the VM with the right size are kept (resume), reassembled on the VM and SHA256-checked.
upload() {
  local src=$1 dst=$2 base sha parts rdir
  base=$(basename "$dst")
  sha=$(sha256sum "$src" | cut -d' ' -f1)
  rdir=/content/up/${base}_${sha:0:12}
  rm -rf "$W/tmp/up"; mkdir -p "$W/tmp/up"
  split -b "$UP_CHUNK" -d -a 4 "$src" "$W/tmp/up/part"
  parts=$(ls "$W/tmp/up" | wc -l)
  vm_sh "mkdir -p $rdir && cd $rdir && stat -c '__HAVE__ %n %s' part* 2>/dev/null; true" > "$W/tmp/have.out" || return 1
  awk '/^__HAVE__/{print $2, $3}' "$W/tmp/have.out" | while read -r n s; do
    [[ -f $W/tmp/up/$n && $(stat -c %s "$W/tmp/up/$n") == "$s" ]] && rm "$W/tmp/up/$n"
  done
  log "upload $src -> $dst ($(du -h "$src" | cut -f1), $parts chunks, $(ls "$W/tmp/up" | wc -l) to send)"
  keepalive_start
  ls "$W/tmp/up" | xargs -r -P "$UP_PAR" -I{} bash -c 'up_chunk "$@"' _ "$SESSION" "$W/tmp/up/{}" "$rdir/{}"
  local xrc=$?
  keepalive_stop
  ((xrc == 0)) || { colab sessions 2>/dev/null | grep -q "^\[$SESSION\]" || fatal "session $SESSION lost during upload"; return 1; }
  vm_sh "cat $rdir/part* > $dst && echo \"__SHA__ \$(sha256sum $dst | cut -d' ' -f1)\"" > "$W/tmp/up.out" || return 1
  grep -q "__SHA__ $sha" "$W/tmp/up.out" || { log "upload SHA mismatch for $dst"; cat "$W/tmp/up.out"; return 1; }
  vm_sh "rm -rf $rdir" >/dev/null
  log "uploaded $dst sha256 ${sha:0:16}"
}

# download REMOTE LOCAL: split on the VM, chunks fetched with retry, reassembled and SHA256-checked.
download() {
  local src=$1 dst=$2 base sha parts i
  base=$(basename "$src")
  vm_sh "rm -rf /content/dl/$base && mkdir -p /content/dl/$base && split -b $DOWN_CHUNK -d -a 4 $src /content/dl/$base/part && echo \"__SHA__ \$(sha256sum $src | cut -d' ' -f1)\" && echo \"__PARTS__ \$(ls /content/dl/$base | wc -l)\"" \
    > "$W/tmp/dl.out" || return 1
  sha=$(awk '/^__SHA__/{print $2}' "$W/tmp/dl.out"); parts=$(awk '/^__PARTS__/{print $2}' "$W/tmp/dl.out")
  [[ -n $sha && -n $parts ]] || { cat "$W/tmp/dl.out"; return 1; }
  log "download $src -> $dst ($parts chunks)"
  rm -rf "$W/tmp/dl"; mkdir -p "$W/tmp/dl"
  for ((i = 0; i < parts; i++)); do
    p=$(printf 'part%04d' "$i")
    rm -f "$W/tmp/dl/$p"
    retry 4 timeout 300 colab download -s "$SESSION" "/content/dl/$base/$p" "$W/tmp/dl/$p" >/dev/null || return 1
  done
  cat "$W"/tmp/dl/part* > "$dst.tmp"
  [[ $(sha256sum "$dst.tmp" | cut -d' ' -f1) == "$sha" ]] || { log "download SHA mismatch for $src"; return 1; }
  mv "$dst.tmp" "$dst"
  vm_sh "rm -rf /content/dl/$base" >/dev/null
  log "downloaded $dst sha256 ${sha:0:16}"
}

# run_job NAME CMD: detached on the VM, log streamed here by polling; sets JOB_RC.
run_job() {
  local name=$1 cmd=$2 off=0 fails=0 line rc
  log "=== $name: $cmd"
  retry 3 timeout 300 colab exec -s "$SESSION" -f "$W/vm/launch.py" --timeout 120 --env "JOB=$name" --env "CMD=$cmd" \
    || fatal "could not launch $name"
  while true; do
    sleep "$POLL_S"
    if timeout 600 colab exec -s "$SESSION" -f "$W/vm/poll.py" --timeout 300 --env "JOB=$name" --env "OFF=$off" > "$W/tmp/poll.out" 2>&1; then
      fails=0
      grep -v '^__POLL__' "$W/tmp/poll.out" | tee -a "$W/logs/$name.log"
      line=$(grep '^__POLL__' "$W/tmp/poll.out" | tail -1)
      [[ -n $line ]] || continue
      off=$(awk '{print $2}' <<< "$line"); rc=$(awk '{print $3}' <<< "$line")
      if [[ $rc != "-" ]]; then JOB_RC=$rc; log "=== $name finished rc=$rc"; return 0; fi
    else
      fails=$((fails + 1)); log "poll failed ($fails): $(tail -3 "$W/tmp/poll.out")"
      if ((fails >= 5)); then session_alive || fatal "session $SESSION gone during $name"; fi
      ((fails >= 15)) && fatal "polling $name failed 15 times"
    fi
  done
}

# fetch NAME REMOTE_DIR_PARENT REL LOCAL_PARENT: tar REL on the VM, download, unpack into LOCAL_PARENT.
fetch() {
  local name=$1 parent=$2 rel=$3 dest=$4 tgz=/content/out/$1.tgz
  vm_sh "mkdir -p /content/out && test -e $parent/$rel && tar czf $tgz -C $parent $rel" > "$W/tmp/tar.out" \
    || { log "nothing to fetch for $name ($parent/$rel)"; return 1; }
  retry 2 download "$tgz" "$OUT/$name.tgz" || return 1
  mkdir -p "$dest" && tar xzf "$OUT/$name.tgz" -C "$dest" || return 1
  log "unpacked $OUT/$name.tgz into $dest/$rel"
}

record() {  # record NAME RC FETCHED
  echo -e "$1\trc=$2\tfetched=$3\t$(date '+%F %T')" >> "$W/status.tsv"
  [[ $2 == 0 && $3 == yes ]] && touch "$W/done/$1"
}

# analysis step: NAME CMD OUTREL(relative to $CODE)
analysis_step() {
  local name=$1 cmd=$2 rel=$3 fetched=no
  [[ -e $W/done/$name ]] && { log "skip $name (done)"; return; }
  [[ -e $REPO/$rel ]] && { log "skip $name: local $rel already exists"; record "$name" exists no; return; }
  run_job "$name" "$cmd"
  fetch "$name" "$CODE" "$rel" "$REPO" && fetched=yes
  record "$name" "$JOB_RC" "$fetched"
}

# training step: SESSION_NAME CONFIG OVERLAY...
train_step() {
  local name=$1 cfg=$2; shift 2
  local fetched=no ov="" o
  [[ -e $W/done/$name ]] && { log "skip $name (done)"; return; }
  [[ -e $REPO/results/$name ]] && { log "skip $name: local results/$name already exists"; record "$name" exists no; return; }
  for o in "$@"; do ov+=" --overlay configs/overlays/$o"; done
  run_job "$name" "python colab/colab_runner.py --code-dir $CODE --drive-root /content/fvlm --device cuda \
--session $name --data-dir /content/data --hf-cache-dir /content/hf_cache --configs $cfg$ov"
  fetch "$name" "$RUNS" "$name" "$REPO/results" && fetched=yes
  record "$name" "$JOB_RC" "$fetched"
}

# ------------------------------------------------------------------ main

[[ ${WAVE15_LIB_ONLY:-0} == 1 ]] && { trap - EXIT; return 0; }  # sourced for a transfer smoke test

log "wave15 start, session $SESSION"
cd "$REPO" || exit 1

# Bundle: src, configs, colab, scripts, requirements.txt + bundle_manifest.json (dirty tree allowed and recorded).
rm -rf "$W/bundle"
"$PYTHON" -c "
import sys; sys.path.insert(0, '.')
from pathlib import Path
import colab.pack_for_colab as p
p.INCLUDE = p.INCLUDE + ('scripts',)
z = p.pack(Path('.').resolve(), Path('dist/colab_out/wave15/bundle'), allow_dirty=True)
print('BUNDLE', z.name)
" || fatal "packing failed"
BUNDLE=$(ls "$W"/bundle/*.zip | head -1)
log "bundle $BUNDLE"

# O11 inputs: the 10 stitch sessions, the two native runs named by native_swap_*.json, the native swap outputs.
O11_INPUTS=(
  results/w14l4-vl3b-mlp-e5 results/w14l4-vl3b-resampler-e5 results/w14l4-vl3b-resampler-lora-e5
  results/w14l4-vl3b-2stage-frozen-e5 results/w13l4-vl3b-2stage-lora-e5 results/w13l4-vl3b-hires518-lora-e5
  results/w13l4-vl3b-s1-infonce-e5 results/w13l4-vl3b-s1-ce-e5 results/w14l4-vl3b-q36-e5 results/w14l4-vl3b-q144-e5
  results/20261201-071440-full/baseline_native_vlm_zero__bf16
  results/w13l4-native-lora-e5/baseline_native_vlm_lora__bf16__epochs5
  results/w14l4_final_evals
)
if [[ ! -e $W/done/label_free_and_cosine ]]; then
  [[ -s $W/o11_inputs.tar ]] || tar cf "$W/o11_inputs.tar" --exclude='*.zip' "${O11_INPUTS[@]}" || fatal "tar of O11 inputs failed"
fi

if session_alive; then log "reusing live session $SESSION"; else
  colab new -s "$SESSION" --gpu "$GPU" || fatal "colab new --gpu $GPU failed"
fi
ENDPOINT=$(colab sessions 2>/dev/null | awk -v s="[$SESSION]" '$1 == s {print $2}')
log "endpoint $ENDPOINT"
# A fresh GPU VM answers 404 on kernel start for a while, and a failed exec drops the session from local state.
sleep 90
for ((k = 1; k <= 20; k++)); do
  colab status -s "$SESSION" 2>&1 | tail -3
  colab sessions 2>/dev/null | grep -q "^\[$SESSION\]" || fatal "session $SESSION lost before first exec"
  VM_SH_TIMEOUT=300 vm_sh "nvidia-smi -L" && break
  ((k == 20)) && fatal "VM never became ready"
  sleep 30
done

retry 2 upload "$BUNDLE" /content/bundle.zip || fatal "bundle upload failed"
for k in 1 2 3; do
  timeout 2400 colab exec -s "$SESSION" -f "$W/vm/setup.py" --timeout 1200 --env "EXPECT_GPU=$EXPECT_GPU" 2>&1 | tee "$W/tmp/setup.out"
  grep -q '^SETUP_OK\|^__GPU_MISMATCH__' "$W/tmp/setup.out" && break
  log "setup attempt $k gave no result"; sleep 15
done
grep -q '^SETUP_OK' "$W/tmp/setup.out" || fatal "VM setup failed (GPU not $EXPECT_GPU or setup error)"
run_job setup_data "python -m src.data.download_mmad --config configs/stitch_dinov2_mlp_qwen.yaml --cache-dir /content/data --mirror-dir /content/mmad_mirror --hf-cache-dir /content/hf_cache"
[[ $JOB_RC == 0 ]] || fatal "MMAD download failed (rc=$JOB_RC)"

# 1. O11
if [[ ! -e $W/done/label_free_and_cosine ]]; then
  if retry 2 upload "$W/o11_inputs.tar" /content/o11_inputs.tar \
      && vm_sh "if [ -f /content/o11_inputs.tar ]; then tar xf /content/o11_inputs.tar -C $CODE && rm /content/o11_inputs.tar; fi; test -d $CODE/results/w14l4_final_evals" >/dev/null; then
    analysis_step label_free_and_cosine "python scripts/stitch_label_free_and_native_cosine.py --data-dir /content/data \
--device cuda --native-swap-dir results/w14l4_final_evals" results/label_free_and_cosine
  else
    log "O11 inputs could not be uploaded: O11 skipped"; record label_free_and_cosine input_upload_failed no
  fi
fi

# 2. O8
analysis_step o8_matched_probes "python scripts/o8_matched_probes.py --data-dir /content/data --device cuda" \
  results/o8_matched_probes

# 3. O23: Stage 1 InfoNCE only
INFONCE=(bf16.yaml epochs5.yaml stage1_infonce_only.yaml)
train_step w15l4-vl3b-2stage-frozen-infonce-e5 configs/stitch_dinov2_resampler_2stage_vl3b.yaml "${INFONCE[@]}"
train_step w15l4-vl3b-hires518-lora-infonce-e5 configs/stitch_dinov2_resampler_hires518_2stage_lora_vl3b.yaml "${INFONCE[@]}"
train_step w15l4-vl3b-q36-infonce-e5 configs/stitch_dinov2_resampler_2stage_lora_vl3b.yaml "${INFONCE[@]}" q36.yaml
train_step w15l4-vl3b-unseen-frozen-infonce-e5 configs/unseen_dinov2_resampler_hires518_2stage_vl3b.yaml "${INFONCE[@]}"
train_step w15l4-vl3b-unseen-lora-infonce-e5 configs/unseen_dinov2_resampler_hires518_2stage_lora_vl3b.yaml "${INFONCE[@]}"
train_step w15l4-vl3b-unseen-logical-infonce-e5 configs/unseen_logical_dinov2_resampler_hires518_2stage_lora_vl3b.yaml "${INFONCE[@]}"

# 4. O21
train_step w15l4-1p5b-mlp-e5 configs/stitch_dinov2_mlp_qwen.yaml bf16.yaml epochs5.yaml
train_step w15l4-vl3b-mlp-2stage-e5 configs/stitch_dinov2_mlp_2stage_vl3b.yaml bf16.yaml epochs5.yaml

# 5. O6
train_step w15l4-vl3b-resampler-1stage-e15 configs/stitch_dinov2_resampler_vl3b.yaml bf16.yaml epochs15.yaml

log "wave15 all steps attempted"

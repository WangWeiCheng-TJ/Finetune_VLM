#!/usr/bin/env bash
# Wave 15 add-on on one headless Colab L4 session: label_free_pixshuf (O11 on the pixel-shuffle run) and
# stage1_only_eval (Stage-1 projectors on the frozen VL-3B LM).
#
#     bash scripts/run_w15_addon_colab.sh
#
# Transfer, keepalive and job helpers are those of scripts/run_wave15_colab.sh: chunked upload into a directory created
# on the VM first, every chunk retried, a failed chunk fails the upload, reassembled files SHA256-checked both ways.
# A step whose dist/colab_out/w15_addon/done/<name> marker exists, or whose local results/<name> exists, is skipped.
# A failed step is recorded in w15_addon/status.tsv, its partial output still downloaded, the next step runs.
# The session is stopped on exit in every case.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"  # colab CLI

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=$REPO/dist/colab_out
W=$OUT/w15_addon
LOG=$OUT/w15_addon.log
SESSION=${SESSION:-w15add}
GPU=L4
EXPECT_GPU="NVIDIA L4"
UP_CHUNK=${UP_CHUNK:-1000000}      # bytes per upload chunk (2 MB already times out)
UP_PAR=${UP_PAR:-2}                # parallel chunk uploads
DOWN_CHUNK=${DOWN_CHUNK:-20000000} # bytes per download chunk
POLL_S=${POLL_S:-60}
CODE=/content/fvlm                 # the commands below use --results-root /content/fvlm/results

mkdir -p "$W"/{done,vm,tmp,logs}
exec > >(tee -a "$LOG") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

# ------------------------------------------------------------------ VM helpers

cat > "$W/vm/sh.py" <<'EOF'
import os, subprocess
cwd = "/content/fvlm" if os.path.isdir("/content/fvlm/src") else "/content"
p = subprocess.Popen(os.environ["CMD"], shell=True, executable="/bin/bash", cwd=cwd,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
print("__RC__", rc, flush=True)
raise SystemExit(rc)
EOF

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
script = f"cd /content/fvlm && ( {os.environ['CMD']} ) > {jobs}/{job}.log 2>&1; echo $? > {jobs}/{job}.rc"
proc = subprocess.Popen(["bash", "-c", script], start_new_session=True, stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
pidf.write_text(str(proc.pid))
print("LAUNCHED", job, flush=True)
EOF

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

# Setup: GPU check, unpack /content/pack.tgz into /content/fvlm, requirements, torch sees the L4.
cat > "$W/vm/setup.py" <<'EOF'
import json, os, shutil, subprocess, sys, tarfile
from pathlib import Path
CODE = Path("/content/fvlm")
name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                      text=True).stdout.strip()
print("GPU_NAME", repr(name), flush=True)
if name != os.environ["EXPECT_GPU"]:
    print("__GPU_MISMATCH__", flush=True)
    raise SystemExit(3)
if CODE.exists():
    shutil.rmtree(CODE)
CODE.mkdir(parents=True)
with tarfile.open("/content/pack.tgz", "r:gz") as tf:
    tf.extractall(CODE)
bm = json.loads((CODE / "bundle_manifest.json").read_text(encoding="utf-8"))
print("PACK", bm["git_commit"], "dirty" if bm["git_dirty"] else "clean", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(CODE / "requirements.txt")], check=True)
import torch
p = torch.cuda.get_device_properties(0)
print(p.name, f"capability {p.major}.{p.minor}", f"{p.total_memory / 2**30:.1f} GB", "torch", torch.__version__, flush=True)
assert p.name == os.environ["EXPECT_GPU"], p.name
print("SETUP_OK", bm["git_commit"], flush=True)
EOF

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

KEEPALIVE_S=${KEEPALIVE_S:-180}
keepalive_start() {
  ( while true; do
      sleep "$KEEPALIVE_S"
      timeout 150 colab exec -s "$SESSION" -f "$W/vm/sh.py" --timeout 60 --env "CMD=true" >/dev/null 2>&1
    done ) &
  KEEPALIVE_PID=$!
}
keepalive_stop() { [[ -n ${KEEPALIVE_PID:-} ]] && { kill "$KEEPALIVE_PID" 2>/dev/null; wait "$KEEPALIVE_PID" 2>/dev/null; }; KEEPALIVE_PID=""; }

# upload LOCAL REMOTE: chunk dir created on the VM first, chunks already there with the right size kept (resume),
# any chunk failing all retries fails the upload, reassembled on the VM and SHA256-checked.
upload() {
  local src=$1 dst=$2 base sha parts rdir
  base=$(basename "$dst")
  sha=$(sha256sum "$src" | cut -d' ' -f1)
  rdir=/content/chunks/${base}_${sha:0:12}
  rm -rf "$W/tmp/up"; mkdir -p "$W/tmp/up"
  split -b "$UP_CHUNK" -d -a 4 "$src" "$W/tmp/up/part"
  parts=$(ls "$W/tmp/up" | wc -l)
  vm_sh "mkdir -p $rdir && cd $rdir && stat -c '__HAVE__ %n %s' part* 2>/dev/null; test -d $rdir" > "$W/tmp/have.out" \
    || { log "could not create $rdir on the VM"; return 1; }
  awk '/^__HAVE__/{print $2, $3}' "$W/tmp/have.out" | while read -r n s; do
    [[ -f $W/tmp/up/$n && $(stat -c %s "$W/tmp/up/$n") == "$s" ]] && rm "$W/tmp/up/$n"
  done
  log "upload $src -> $dst ($(du -h "$src" | cut -f1), $parts chunks, $(ls "$W/tmp/up" | wc -l) to send)"
  keepalive_start
  ls "$W/tmp/up" | xargs -r -P "$UP_PAR" -I{} bash -c 'up_chunk "$@"' _ "$SESSION" "$W/tmp/up/{}" "$rdir/{}"
  local xrc=$?
  keepalive_stop
  ((xrc == 0)) || { colab sessions 2>/dev/null | grep -q "^\[$SESSION\]" || fatal "session $SESSION lost during upload"; return 1; }
  vm_sh "n=\$(ls $rdir | wc -l); test \$n -eq $parts || { echo \"__COUNT__ \$n != $parts\"; exit 1; }; cat $rdir/part* > $dst && echo \"__SHA__ \$(sha256sum $dst | cut -d' ' -f1)\"" > "$W/tmp/up.out" \
    || { cat "$W/tmp/up.out"; return 1; }
  grep -q "__SHA__ $sha" "$W/tmp/up.out" || { log "upload SHA mismatch for $dst"; cat "$W/tmp/up.out"; return 1; }
  vm_sh "rm -rf $rdir" >/dev/null
  log "uploaded $dst sha256 ${sha:0:16}"
}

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

run_job() {  # run_job NAME CMD: detached on the VM, log streamed here by polling; sets JOB_RC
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

fetch() {  # fetch NAME REMOTE_PARENT REL LOCAL_PARENT: tar REL on the VM, download, unpack into LOCAL_PARENT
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

step() {  # step NAME CMD: output in $CODE/results/NAME, fetched into $REPO/results/NAME
  local name=$1 cmd=$2 fetched=no
  [[ -e $W/done/$name ]] && { log "skip $name (done)"; return; }
  [[ -e $REPO/results/$name ]] && { log "skip $name: local results/$name already exists"; record "$name" exists no; return; }
  run_job "$name" "$cmd"
  fetch "$name" "$CODE/results" "$name" "$REPO/results" && fetched=yes
  record "$name" "$JOB_RC" "$fetched"
}

# ------------------------------------------------------------------ main

log "w15 add-on start, session $SESSION"
cd "$REPO" || exit 1

# Pack: code + the pixshuf run + the 3 Stage-1 runs' manifest / stage1_projector, plus a bundle_manifest.json so
# git_info() records the commit on the VM.
S1_INPUTS=(
  results/w14l4-vl3b-2stage-frozen-e5/stitch_dinov2_resampler_2stage_vl3b__bf16__epochs5
  results/w15l4-vl3b-mlp-2stage-e5/stitch_dinov2_mlp_2stage_vl3b__bf16__epochs5
  results/w13l4-vl3b-2stage-lora-e5/stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5
)
PACK_FILES=(src configs colab scripts requirements.txt results/w14l4-vl3b-pixshuf-2stage-lora-e5)
for d in "${S1_INPUTS[@]}"; do PACK_FILES+=("$d/run_manifest.json" "$d/stage1_projector.pt"); done
for f in "${PACK_FILES[@]}"; do [[ -e $f ]] || fatal "missing pack input $f"; done
COMMIT=$(git rev-parse HEAD) || fatal "git rev-parse failed"
DIRTY=$([[ -n $(git status --porcelain) ]] && echo true || echo false)
rm -rf "$W/meta"; mkdir -p "$W/meta"
printf '{"git_commit": "%s", "git_dirty": %s, "source": "run_w15_addon_colab.sh tar pack", "files": []}\n' \
  "$COMMIT" "$DIRTY" > "$W/meta/bundle_manifest.json"
tar czf "$W/pack.tgz" --exclude='__pycache__' -C "$REPO" "${PACK_FILES[@]}" -C "$W/meta" bundle_manifest.json \
  || fatal "packing failed"
log "pack $W/pack.tgz $(du -h "$W/pack.tgz" | cut -f1), commit $COMMIT dirty=$DIRTY"

if session_alive; then log "reusing live session $SESSION"; else
  colab new -s "$SESSION" --gpu "$GPU" || fatal "colab new --gpu $GPU failed"
fi
ENDPOINT=$(colab sessions 2>/dev/null | awk -v s="[$SESSION]" '$1 == s {print $2}')
log "endpoint $ENDPOINT"
sleep 90  # a fresh GPU VM answers 404 on kernel start for a while
for ((k = 1; k <= 20; k++)); do
  colab status -s "$SESSION" 2>&1 | tail -3
  colab sessions 2>/dev/null | grep -q "^\[$SESSION\]" || fatal "session $SESSION lost before first exec"
  VM_SH_TIMEOUT=300 vm_sh "nvidia-smi -L" && break
  ((k == 20)) && fatal "VM never became ready"
  sleep 30
done

retry 2 upload "$W/pack.tgz" /content/pack.tgz || fatal "pack upload failed"
for k in 1 2 3; do
  timeout 2400 colab exec -s "$SESSION" -f "$W/vm/setup.py" --timeout 1200 --env "EXPECT_GPU=$EXPECT_GPU" 2>&1 | tee "$W/tmp/setup.out"
  grep -q '^SETUP_OK\|^__GPU_MISMATCH__' "$W/tmp/setup.out" && break
  log "setup attempt $k gave no result"; sleep 15
done
grep -q '^SETUP_OK' "$W/tmp/setup.out" || fatal "VM setup failed (GPU not $EXPECT_GPU or setup error)"
run_job setup_data "python -m src.data.download_mmad --config configs/stitch_dinov2_mlp_qwen.yaml --cache-dir /content/data --mirror-dir /content/mmad_mirror --hf-cache-dir /content/hf_cache"
[[ $JOB_RC == 0 ]] || fatal "MMAD download failed (rc=$JOB_RC)"

step label_free_pixshuf "python scripts/stitch_label_free_and_native_cosine.py --data-dir /content/data --device cuda \
--results-root /content/fvlm/results --config-json configs/eval/label_free_pixshuf.json \
--out-dir /content/fvlm/results/label_free_pixshuf"

step stage1_only_eval "python scripts/eval_stage1_only.py --data-dir /content/data --device cuda \
--results-root /content/fvlm/results --out-dir /content/fvlm/results/stage1_only_eval"

log "w15 add-on all steps attempted"

#!/usr/bin/env bash
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
WORK=$REPO/dist/colab_out/stage1_only
LOG=$REPO/dist/colab_out/stage1_only.log
S=w15s1
COLAB="$HOME/.local/bin/colab"

mkdir -p "$WORK"
exec > >(tee -a "$LOG") 2>&1

ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*"; }

cleanup() {
  log "stopping session $S"
  "$COLAB" stop -s "$S" >/dev/null 2>&1 || true
}
trap cleanup EXIT

log "packing code + 3 stage1_projector checkpoints..."
tar -czf "$WORK/stage1_pack.tgz" -C "$REPO" \
  src configs colab scripts requirements.txt \
  results/w14l4-vl3b-2stage-frozen-e5/stitch_dinov2_resampler_2stage_vl3b__bf16__epochs5/run_manifest.json \
  results/w14l4-vl3b-2stage-frozen-e5/stitch_dinov2_resampler_2stage_vl3b__bf16__epochs5/stage1_projector.pt \
  results/w15l4-vl3b-mlp-2stage-e5/stitch_dinov2_mlp_2stage_vl3b__bf16__epochs5/run_manifest.json \
  results/w15l4-vl3b-mlp-2stage-e5/stitch_dinov2_mlp_2stage_vl3b__bf16__epochs5/stage1_projector.pt \
  results/w13l4-vl3b-2stage-lora-e5/stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5/run_manifest.json \
  results/w13l4-vl3b-2stage-lora-e5/stitch_dinov2_resampler_2stage_lora_vl3b__bf16__epochs5/stage1_projector.pt

rm -rf "$WORK/chunks" && mkdir -p "$WORK/chunks"
split -b 1000000 -d -a 4 "$WORK/stage1_pack.tgz" "$WORK/chunks/part"
SHA=$(sha256sum "$WORK/stage1_pack.tgz" | awk '{print $1}')
NCHUNKS=$(ls "$WORK/chunks" | wc -l)
log "packed stage1_pack.tgz ($NCHUNKS chunks, sha256=${SHA:0:16})"

log "creating Colab L4 session $S..."
"$COLAB" new -s "$S" --gpu L4
echo "print('keepalive', flush=True)" > "$WORK/keepalive.py"

i=0
for f in "$WORK/chunks"/part*; do
  bn=$(basename "$f")
  for attempt in 1 2 3; do
    if timeout 120 "$COLAB" upload -s "$S" "$f" "/content/chunks/$bn" >/dev/null 2>&1; then
      break
    fi
    sleep 3
  done
  i=$((i + 1))
  if (( i % 10 == 0 )); then
    log "uploaded $i/$NCHUNKS"
    timeout 60 "$COLAB" exec -s "$S" -f "$WORK/keepalive.py" || true
  fi
done
log "all $NCHUNKS chunks uploaded"

cat > "$WORK/run_remote.py" <<EOF
import hashlib, glob, shutil, subprocess, sys, tarfile
from pathlib import Path

pack = Path("/content/stage1_pack.tgz")
with open(pack, "wb") as out:
    for p in sorted(glob.glob("/content/chunks/part*")):
        out.write(Path(p).read_bytes())
got = hashlib.sha256(pack.read_bytes()).hexdigest()
assert got == "$SHA", f"sha mismatch: {got} != $SHA"
print("SHA_OK", got[:16], flush=True)

code = Path("/content/fvlm")
if code.exists():
    shutil.rmtree(code)
code.mkdir(parents=True)
with tarfile.open(pack, "r:gz") as tf:
    tf.extractall(code)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(code / "requirements.txt")], check=True)
import torch
p = torch.cuda.get_device_properties(0)
print("GPU:", p.name, f"{p.total_memory/2**30:.1f} GB", flush=True)
assert p.name.startswith("NVIDIA L4"), f"unexpected GPU: {p.name}"

subprocess.run([
    sys.executable, "-m", "src.data.download_mmad",
    "--config", "configs/stitch_dinov2_mlp_qwen.yaml",
    "--cache-dir", "/content/data",
    "--mirror-dir", "/content/mmad_mirror",
    "--hf-cache-dir", "/content/hf_cache",
], cwd=code, check=True)

out_dir = code / "results" / "stage1_only_eval"
if out_dir.exists():
    shutil.rmtree(out_dir)

subprocess.run([
    sys.executable, "scripts/eval_stage1_only.py",
    "--data-dir", "/content/data",
    "--device", "cuda",
    "--results-root", str(code / "results"),
    "--out-dir", str(out_dir),
], cwd=code, check=True)

with tarfile.open("/content/stage1_only_out.tgz", "w:gz") as tf:
    tf.add(out_dir, arcname="stage1_only_eval")
print("STAGE1_ONLY_DONE", flush=True)
EOF

log "executing remote script..."
"$COLAB" exec -s "$S" -f "$WORK/run_remote.py" --timeout 0

log "downloading result..."
"$COLAB" download -s "$S" /content/stage1_only_out.tgz "$WORK/stage1_only_out.tgz"
tar -xzf "$WORK/stage1_only_out.tgz" -C "$REPO/results"
log "DONE -> results/stage1_only_eval/"

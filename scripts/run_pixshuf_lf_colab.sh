#!/usr/bin/env bash
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
WORK=$REPO/dist/colab_out/pixshuf_lf
LOG=$REPO/dist/colab_out/pixshuf_lf.log
S=w15pix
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

# Pack code + pixshuf run directory into one archive
log "packing bundle + pixshuf run..."
tar -czf "$WORK/pixshuf_pack.tgz" -C "$REPO" \
  src configs colab scripts requirements.txt \
  results/w14l4-vl3b-pixshuf-2stage-lora-e5

# Split into 1MB chunks for reliable upload
rm -rf "$WORK/chunks" && mkdir -p "$WORK/chunks"
split -b 1000000 -d -a 4 "$WORK/pixshuf_pack.tgz" "$WORK/chunks/part"
SHA=$(sha256sum "$WORK/pixshuf_pack.tgz" | awk '{print $1}')
NCHUNKS=$(ls "$WORK/chunks" | wc -l)
log "packed pixshuf_pack.tgz ($NCHUNKS chunks, sha256=${SHA:0:16})"

# Create L4 session
log "creating Colab L4 session $S..."
"$COLAB" new -s "$S" --gpu L4
echo "print('keepalive', flush=True)" > "$WORK/keepalive.py"

# Upload chunks with retry + keep-alive every 10 chunks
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

# Run on Colab L4
cat > "$WORK/run_remote.py" <<EOF
import hashlib, os, shutil, subprocess, sys, tarfile, glob
from pathlib import Path

pack = Path("/content/pixshuf_pack.tgz")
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

out_dir = code / "results" / "label_free_pixshuf"
if out_dir.exists():
    shutil.rmtree(out_dir)

subprocess.run([
    sys.executable, "scripts/stitch_label_free_and_native_cosine.py",
    "--data-dir", "/content/data",
    "--device", "cuda",
    "--results-root", str(code / "results"),
    "--config-json", "configs/eval/label_free_pixshuf.json",
    "--out-dir", str(out_dir),
], cwd=code, check=True)

with tarfile.open("/content/pixshuf_lf_out.tgz", "w:gz") as tf:
    tf.add(out_dir, arcname="label_free_pixshuf")
print("PIXSHUF_LF_DONE", flush=True)
EOF

log "executing remote script..."
"$COLAB" exec -s "$S" -f "$WORK/run_remote.py" --timeout 0

log "downloading result..."
"$COLAB" download -s "$S" /content/pixshuf_lf_out.tgz "$WORK/pixshuf_lf_out.tgz"
tar -xzf "$WORK/pixshuf_lf_out.tgz" -C "$REPO/results"
log "DONE -> results/label_free_pixshuf/"

import json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

CODE = Path("/content/finetune_vlm")


def stream(cmd):
    print(" ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


if CODE.exists():
    shutil.rmtree(CODE)
with zipfile.ZipFile("/content/bundle.zip") as zf:
    zf.extractall(CODE)
bm = json.loads((CODE / "bundle_manifest.json").read_text(encoding="utf-8"))
assert bm["git_commit"].startswith(os.environ["EXPECT_COMMIT"]) and not bm["git_dirty"], bm["git_commit"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(CODE / "requirements.txt")], check=True)
sys.path.insert(0, str(CODE))
from colab.colab_runner import verify_bundle
verify_bundle(CODE)

import torch
p = torch.cuda.get_device_properties(0)
print(p.name, f"capability {p.major}.{p.minor}", f"{p.total_memory / 2**30:.1f} GB", flush=True)
assert p.name.startswith(os.environ["EXPECT_GPU"]), f"got {p.name}: stop the session, do not run on another GPU"

assert stream([sys.executable, "-m", "src.data.download_mmad", "--config", "configs/stitch_dinov2_mlp_qwen.yaml",
               "--cache-dir", "/content/data", "--mirror-dir", "/content/mmad_mirror",
               "--hf-cache-dir", "/content/hf_cache"]) == 0
toy = os.environ["TOY_CONFIGS"].split()
assert stream([sys.executable, "colab/colab_runner.py", "--code-dir", str(CODE), "--drive-root", "/content/fvlm",
               "--device", "cuda", "--session", "toy-preflight", "--toy", "--configs", *toy]) == 0
print("SETUP_OK", bm["git_commit"], flush=True)

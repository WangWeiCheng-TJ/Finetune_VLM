import os, subprocess, sys
from pathlib import Path

CODE, ROOT = Path("/content/finetune_vlm"), Path("/content/fvlm")
session = os.environ["SESSION"]
cmd = [sys.executable, "colab/colab_runner.py", "--code-dir", str(CODE), "--drive-root", str(ROOT),
       "--device", "cuda", "--session", session, "--data-dir", "/content/data", "--hf-cache-dir", "/content/hf_cache",
       "--configs", *os.environ["CONFIGS"].split()]
for o in os.environ.get("OVERLAYS", "").split():
    cmd += ["--overlay", o]
print(" ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
sys.path.insert(0, str(CODE))
from colab.colab_runner import zip_session
print("ARCHIVE", zip_session(ROOT / "runs" / session), "EXIT", rc, flush=True)

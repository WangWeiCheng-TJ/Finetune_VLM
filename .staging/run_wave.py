#!/usr/bin/env python3
"""
Non-interactive Claude Code runner for autonomous wave execution.
"""
import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--brief", required=True, help="Path to brief markdown file")
    parser.add_argument("--log", required=True, help="Path to output log file")
    parser.add_argument("--model", default="opus")
    parser.add_argument("--effort", default="max")
    parser.add_argument("--workdir", default=r"d:\Github\Finetune_VLM")
    args = parser.parse_args()

    claude_bin = shutil.which("claude")
    if not claude_bin:
        print("ERROR: claude binary not found", file=sys.stderr)
        return 1

    brief_path = Path(args.brief).resolve()
    log_path = Path(args.log).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    prompt = (
        f"請立即用 Read 讀取 `{brief_path.as_posix()}` 的完整規格書，"
        f"並讀取 `D:/Github/work-style/writing-style/SKILL.md`、`banned.md`、`lexicon.md`、"
        f"`D:/Github/work-style/coding-workflow/SKILL.md`、`research.md`、`lessons.md`。"
        f"接著在 `{Path(args.workdir).as_posix()}` 直接執行到底（不需停下等確認）："
        f"完成公開瑕疵+Caption資料集與模型實證查核、無廢話文獻與1頁research_brief、"
        f"Frozen預訓練DINOv2 + 2層MLP Projector + Frozen LLM 拼貼架構、三大卡關診斷器（Norm/Cosine坍縮、Image-Swap敏感度、DINOv2 Linear Probe上界）、"
        f"Colab上傳/GPU執行/拉回腳本與 `.ipynb`、以及本地 CPU 單元測試與冒煙測試 100% 通過並 git commit！"
    )

    cmd = [
        claude_bin,
        "-p",
        prompt,
        "--model",
        args.model,
        "--effort",
        args.effort,
        "--dangerously-skip-permissions",
        "--add-dir",
        r"D:\Github\work-style",
        "--add-dir",
        args.workdir,
    ]

    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    start_ts = datetime.now().isoformat(timespec="seconds")
    with log_path.open("w", encoding="utf-8") as fh:
        fh.write(f"# START: {start_ts}\n# CMD: {' '.join(cmd)}\n\n")
        fh.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=args.workdir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
            fh.flush()
        proc.wait()
        end_ts = datetime.now().isoformat(timespec="seconds")
        fh.write(f"\n# END: {end_ts} | EXIT_CODE: {proc.returncode}\n")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

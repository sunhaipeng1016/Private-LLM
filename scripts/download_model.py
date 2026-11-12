"""从 ModelScope 下载基线模型。

两条路线：
  --source gguf  下载现成量化 GGUF（最快，零转换）
  --source hf    下载 HF safetensors 权重（供 convert_to_gguf.py 或微调使用）

权重一律不入 git，下载到 ./models/（见 .gitignore）。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HF_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
GGUF_REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
GGUF_FILE = "qwen2.5-0.5b-instruct-q4_k_m.gguf"


def main() -> int:
    parser = argparse.ArgumentParser(description="下载判断层基线模型")
    parser.add_argument("--source", choices=["gguf", "hf"], default="gguf")
    parser.add_argument("--repo-id", default=None, help="覆盖默认 ModelScope 仓库 ID")
    parser.add_argument("--file", default=None, help="GGUF 仓库内的文件名（--source gguf）")
    parser.add_argument("--out", default=None, help="输出目录或文件路径")
    parser.add_argument("--revision", default="master")
    args = parser.parse_args()

    try:
        from modelscope import snapshot_download
        from modelscope.hub.file_download import model_file_download
    except ImportError:
        print("缺少 modelscope，请先执行：pip install -r requirements.txt")
        return 1

    if args.source == "hf":
        repo = args.repo_id or HF_REPO
        out = Path(args.out or "./models/base-0.5b").resolve()
        out.mkdir(parents=True, exist_ok=True)
        print(f"下载 HF 权重 {repo} -> {out}")
        snapshot_download(repo, local_dir=str(out), revision=args.revision)
        print(f"[OK] HF 权重就绪：{out}")
        print(f"下一步：python scripts/convert_to_gguf.py --input {out}")
        return 0

    repo = args.repo_id or GGUF_REPO
    fname = args.file or GGUF_FILE
    target = Path(args.out or "./models/qwen2.5-0.5b-instruct-q4_k_m.gguf").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"下载 GGUF {repo}/{fname} -> {target}")
    try:
        local = model_file_download(
            model_id=repo,
            file_path=fname,
            revision=args.revision,
            local_dir=str(target.parent),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"GGUF 下载失败：{exc}")
        print("可能原因：该仓库不存在 / 文件名不同 / 网络问题。")
        print("  - 用 --repo-id 与 --file 指定你确认存在的 GGUF 仓库与文件；")
        print("  - 或改走路线 B：--source hf 下载权重后用 convert_to_gguf.py 自行转换。")
        return 1

    local_path = Path(local)
    if local_path.resolve() != target.resolve():
        shutil.copy2(local_path, target)
    print(f"[OK] GGUF 就绪：{target} ({target.stat().st_size / 1024 / 1024:.1f} MiB)")
    print("确认 config.env 的 MODEL_GGUF 指向该文件，然后启动服务。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
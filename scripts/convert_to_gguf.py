"""把 HF safetensors 权重转成 FP16 GGUF 再量化，产出可直接给 llama-server 加载的文件。

前置：
  python scripts/setup_llama_cpp.py --with-source   # 预编译包不含转换脚本
  pip install -r requirements-train.txt            # convert_hf_to_gguf.py 依赖 torch/transformers

流程：convert_hf_to_gguf.py -> FP16 GGUF -> llama-quantize -> Q4_K_M（或其他档位）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config  # noqa: E402


def find_file(name: str, roots: list[Path]) -> Path | None:
    for root in roots:
        if not root.exists():
            continue
        hit = next((p for p in root.rglob(name) if p.is_file()), None)
        if hit:
            return hit
    return None


def find_binary(name: str, roots: list[Path]) -> Path | None:
    for root in roots:
        if not root.exists():
            continue
        for candidate in (root / name, root / f"{name}.exe"):
            if candidate.is_file():
                return candidate
        hit = next(
            (p for p in root.rglob(f"{name}*") if p.is_file() and p.suffix in ("", ".exe")),
            None,
        )
        if hit:
            return hit
    return None


def run(cmd: list[str], label: str) -> None:
    print(f"\n>>> {label}\n    {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="HF 权重 -> GGUF -> 量化")
    parser.add_argument("--input", default="./models/base-0.5b", help="HF 权重目录（含 config.json）")
    parser.add_argument("--out", default=None, help="最终 GGUF 路径，默认取 config.env 的 MODEL_GGUF")
    parser.add_argument("--quant", default="Q4_K_M", help="量化档位，如 Q4_K_M / Q8_0 / F16")
    parser.add_argument("--keep-f16", action="store_true", help="保留中间 FP16 GGUF（体积较大）")
    args = parser.parse_args()

    try:
        cfg = load_config()
    except FileNotFoundError as exc:
        print(exc)
        return 1

    model_dir = Path(args.input).resolve()
    if not (model_dir / "config.json").exists():
        print(f"不是有效的 HF 模型目录（缺 config.json）：{model_dir}")
        print("先执行：python scripts/download_model.py --source hf")
        return 1

    def resolve(value: str) -> Path:
        path = Path(value)
        return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

    src_dir = resolve(cfg.get("LLAMA_CPP_DIR", "./third_party/llama.cpp/src"))
    bin_dir = resolve(cfg.get("LLAMA_SERVER", "./third_party/llama.cpp/bin/llama-server")).parent
    roots = [src_dir, bin_dir]

    converter = find_file("convert_hf_to_gguf.py", roots)
    quantizer = find_binary("llama-quantize", roots)
    if not converter or not quantizer:
        print("缺少转换工具：")
        if not converter:
            print("  未找到 convert_hf_to_gguf.py —— 预编译发行包不含 Python 转换脚本。")
            print("  执行 python scripts/setup_llama_cpp.py --with-source 下载源码，")
            print("  并把 config.env 的 LLAMA_CPP_DIR 指向源码目录。")
        if not quantizer:
            print("  未找到 llama-quantize —— 请确认预编译包已解压到 LLAMA_SERVER 所在目录。")
        return 1

    out_path = Path(args.out or cfg.get("MODEL_GGUF", "./models/qwen2.5-0.5b-instruct-q4_k_m.gguf")).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f16 = out_path.with_name(out_path.stem + "-f16.gguf")

    try:
        run(
            [sys.executable, str(converter), str(model_dir), "--outfile", str(f16), "--outtype", "f16"],
            "1/2 转为 FP16 GGUF",
        )
        if args.quant.upper() in ("F16", "FP16", "NONE"):
            f16.replace(out_path)
        else:
            run(
                [str(quantizer), str(f16), str(out_path), args.quant.upper()],
                f"2/2 量化为 {args.quant.upper()}",
            )
            if not args.keep_f16:
                f16.unlink(missing_ok=True)
    except subprocess.CalledProcessError as exc:
        print(f"转换失败（退出码 {exc.returncode}）。")
        print("常见原因：缺少 torch/transformers —— 执行 pip install -r requirements-train.txt")
        return 1
    except FileNotFoundError as exc:
        print(f"命令未找到：{exc}")
        return 1

    print(f"\n[OK] {out_path} ({out_path.stat().st_size / 1024 / 1024:.1f} MiB)")
    print("确认 config.env 的 MODEL_GGUF 指向该文件，然后启动服务并跑 scripts/smoke_test.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
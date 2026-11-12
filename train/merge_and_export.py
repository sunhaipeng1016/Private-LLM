"""合并 LoRA adapter 到基座，再导出为可直接部署的量化 GGUF。

前置：
  pip install -r requirements-train.txt
  python scripts/setup_llama_cpp.py --with-source   # 需要 convert_hf_to_gguf.py
  python scripts/download_model.py --source hf     # ./models/base-0.5b

产出默认由 config.env 的 MODEL_GGUF 派生（把 .gguf 替换为 -finetuned.gguf，
例如 ./models/qwen2.5-0.5b-instruct-q4_k_m-finetuned.gguf），不覆盖基线；也可用 --out 指定。
改 config.env 的 MODEL_GGUF 指向该文件即可与基线做 A/B。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="合并 LoRA 并导出量化 GGUF")
    parser.add_argument("--adapter", default="./adapters/cs-judge-lora")
    parser.add_argument("--base", default="./models/base-0.5b")
    parser.add_argument("--finetuned", default="./models/finetuned-0.5b")
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--out", default=None, help="最终 GGUF 路径")
    args = parser.parse_args()

    try:
        cfg = load_config()
    except FileNotFoundError as exc:
        print(exc)
        return 1
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
    except ImportError:
        print("缺少训练依赖，请先执行：pip install -r requirements-train.txt")
        return 1

    adapter_dir = Path(args.adapter).resolve()
    base_dir = Path(args.base).resolve()
    finetuned_dir = Path(args.finetuned).resolve()
    if not (adapter_dir / "adapter_config.json").exists():
        print(f"不是有效的 LoRA adapter 目录（缺 adapter_config.json）：{adapter_dir}")
        return 1
    if not (base_dir / "config.json").exists():
        print(f"基座权重不存在：{base_dir}")
        print("先执行：python scripts/download_model.py --source hf")
        return 1

    finetuned_dir.mkdir(parents=True, exist_ok=True)
    print(f"合并 {adapter_dir} -> {finetuned_dir}")
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            str(base_dir), torch_dtype="auto", device_map="cpu"
        )
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        finetuned_model = peft_model.merge_and_unload()
        finetuned_model.save_pretrained(str(finetuned_dir), safe_serialization=True)
        AutoTokenizer.from_pretrained(str(base_dir)).save_pretrained(str(finetuned_dir))
    except Exception as exc:  # noqa: BLE001
        print(f"合并失败：{exc}")
        return 1
    print("[OK] 合并完成")

    out = args.out or cfg.get("MODEL_GGUF", "").replace(
        ".gguf", "-finetuned.gguf"
    ) or "./models/qwen2.5-0.5b-instruct-q4_k_m-finetuned.gguf"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "convert_to_gguf.py"),
        "--input", str(finetuned_dir),
        "--quant", args.quant,
        "--out", out,
    ]
    print(f"\n>>> 导出 GGUF：{' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"导出失败（退出码 {exc.returncode}）")
        return 1
    print(f"\n[OK] {out}")
    print("把 config.env 的 MODEL_GGUF 指向该文件后重启服务，再跑 eval/run_eval.py --split test 与基线对比。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
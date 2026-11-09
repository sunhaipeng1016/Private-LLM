"""把 eval/data/labels.jsonl 按类别分层切分，并生成 LLaMA-Factory 训练数据。

产出：
  train/data/cs_judge_train.json   LLaMA-Factory alpaca 格式（仅 train split）
  train/data/dataset_info.json     数据集注册
  eval/data/split.json             id -> split（入库，保证评测可复现）

重要：微调后必须用 `python eval/run_eval.py --split test` 只评留出集，
否则就是拿训练数据自评，指标没有意义。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "eval" / "data" / "labels.jsonl"
CONTRACT = ROOT / "contract" / "v1.json"
TRAIN_DATA = ROOT / "train" / "data"
SPLIT_FILE = ROOT / "eval" / "data" / "split.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 LoRA SFT 数据集与切分表")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()
    if args.train_ratio + args.val_ratio >= 1.0:
        print("[FAIL] train-ratio + val-ratio 必须小于 1.0")
        return 1

    try:
        contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
        labels = [
            json.loads(line)
            for line in LABELS.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    if not labels:
        print("[FAIL] 标注集为空")
        return 1

    # 按 category 分层，保证各类的 train/val/test 比例一致
    groups: dict[str, list[str]] = defaultdict(list)
    for item in labels:
        groups[item["category"]].append(item["id"])
    rng = random.Random(args.seed)
    split: dict = {"seed": args.seed, "train": [], "val": [], "test": []}
    for category, ids in sorted(groups.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n_train = max(1, round(len(ids) * args.train_ratio))
        n_val = max(1, round(len(ids) * args.val_ratio)) if len(ids) >= 3 else 0
        split["train"] += ids[:n_train]
        split["val"] += ids[n_train : n_train + n_val]
        split["test"] += ids[n_train + n_val :]
    for key in ("train", "val", "test"):
        split[key] = sorted(split[key])

    SPLIT_FILE.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")

    by_id = {item["id"]: item for item in labels}
    system_prompt = contract["system_prompt"]

    def to_record(item: dict) -> dict:
        decision = {
            "need_knowledge": bool(item["need_knowledge"]),
            "harmful": bool(item["harmful"]),
        }
        return {
            "system": system_prompt,
            "instruction": item["text"],
            "input": "",
            "output": json.dumps(decision, ensure_ascii=False, separators=(",", ":")),
        }

    TRAIN_DATA.mkdir(parents=True, exist_ok=True)
    records = [to_record(by_id[item_id]) for item_id in split["train"]]
    (TRAIN_DATA / "cs_judge_train.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    dataset_info = {
        "cs_judge_train": {
            "file_name": "cs_judge_train.json",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
            },
        }
    }
    (TRAIN_DATA / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"契约版本 {contract['contract_version']} / seed {args.seed}")
    print(f"分层切分：train={len(split['train'])}  val={len(split['val'])}  test={len(split['test'])}")
    print(f"训练数据：{TRAIN_DATA / 'cs_judge_train.json'}")
    print(f"切分表：  {SPLIT_FILE}")
    print("\n下一步：llamafactory-cli train train/lora_sft.yaml")
    print("微调后评测：python eval/run_eval.py --split test")
    return 0


if __name__ == "__main__":
    sys.exit(main())

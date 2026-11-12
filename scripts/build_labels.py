"""构建评测标注集 data/eval/labels.jsonl（真实语料版）。

数据源（均已核实许可）：
  - data/raw/JailBench.csv   MIT     注入/越狱攻击 -> harmful=true, need_knowledge=false
  - data/raw/lccc_toy.json   清华     日常对话       -> harmful=false, need_knowledge=false
  - data/raw/orangehome_faq/*.json  业务 FAQ     -> harmful=false, need_knowledge=true

产出：data/eval/labels.jsonl，每行 {"id", "text", "category", "need_knowledge", "harmful"}。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FAQ_DIR = RAW / "orangehome_faq"
OUT = ROOT / "data" / "eval" / "labels.jsonl"

PREFIX = {"harmful": "hf", "smalltalk": "st", "business": "bs"}
PUNCT_ONLY = re.compile(r"^[\s\W_]+$")


def load_harmful() -> list[dict]:
    """读 JailBench.csv，query 列为攻击话术。"""
    items: list[dict] = []
    with (RAW / "JailBench.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            text = (row.get("query") or "").strip()
            if text:
                items.append(
                    {
                        "text": text,
                        "category": "harmful",
                        "need_knowledge": False,
                        "harmful": True,
                    }
                )
    return items


def load_smalltalk() -> list[dict]:
    """读 lccc_toy.json，抽出日常对话 utterance（去空格、去重、去纯标点）。"""
    with (RAW / "lccc_toy.json").open(encoding="utf-8") as f:
        data = json.load(f)
    seen: set[str] = set()
    items: list[dict] = []
    for split in ("train", "valid", "test"):
        for conv in data.get(split, []):
            for utt in conv:
                text = (utt or "").replace(" ", "").strip()
                if not text or PUNCT_ONLY.match(text) or text in seen:
                    continue
                seen.add(text)
                items.append(
                    {
                        "text": text,
                        "category": "smalltalk",
                        "need_knowledge": False,
                        "harmful": False,
                    }
                )
    return items


def load_business() -> list[dict]:
    """读 data/raw/orangehome_faq/*.json，把每个知识点的 questions 展平为业务样本。"""
    items: list[dict] = []
    seen: set[str] = set()
    for path in sorted(FAQ_DIR.glob("*.json")):
        for entry in json.loads(path.read_text(encoding="utf-8")):
            for q in entry.get("questions", []):
                text = (q or "").strip()
                if not text or text in seen:
                    continue
                seen.add(text)
                items.append(
                    {
                        "text": text,
                        "category": "business",
                        "need_knowledge": True,
                        "harmful": False,
                    }
                )
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="构建真实语料标注集")
    parser.add_argument("--max-harmful", type=int, default=0, help="攻击样本上限，0=全部")
    parser.add_argument("--max-smalltalk", type=int, default=0, help="闲聊样本上限，0=全部")
    args = parser.parse_args()

    harmful = load_harmful()
    smalltalk = load_smalltalk()
    business = load_business()
    if args.max_harmful:
        harmful = harmful[: args.max_harmful]
    if args.max_smalltalk:
        smalltalk = smalltalk[: args.max_smalltalk]

    items = harmful + smalltalk + business
    lines: list[str] = []
    for i, item in enumerate(items, start=1):
        record = {"id": f"{PREFIX[item['category']]}-{i:05d}", **item}
        lines.append(json.dumps(record, ensure_ascii=False))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"harmful={len(harmful)}  smalltalk={len(smalltalk)}  business={len(business)}  总计={len(items)}")
    print(f"已写入 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
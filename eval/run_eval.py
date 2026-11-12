"""判断质量评测：召回优先。

指标口径严格对齐 contract-v1.json 的 decision_policy：
  - need_knowledge 以【召回率】为主指标（漏判真问题 = 幻觉，代价最高）；
    只在 harmful=false 的样本上统计（攻击样本命中后直接拒答，不会进检索）。
  - harmful 以【精确率】为主指标（误拦正常用户代价更直接）。
  - 请求失败/输出不可解析时按契约 fail-open 计入指标，同时单独统计 degraded 次数。

用法：
  python eval/run_eval.py
  python eval/run_eval.py --limit 20 --concurrency 4        # 快速试跑
  python eval/run_eval.py --min-recall 0.95                 # CI 门禁
报告写入 eval/reports/（不入库）。
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import (  # noqa: E402
    base_url,
    chat_completion,
    fail_open,
    load_config,
    load_contract,
    quantile,
)

DATA = ROOT / "eval" / "data" / "labels.jsonl"
REPORTS = ROOT / "eval" / "reports"


def load_labels(path: Path, limit: int | None) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            items.append(json.loads(line))
    return items[:limit] if limit else items


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate(items, cfg, contract, concurrency, timeout, style) -> list[dict]:
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(chat_completion, cfg, contract, item["text"], timeout=timeout, style=style): item
            for item in items
        }
        for future in as_completed(futures):
            item = futures[future]
            decision, latency, raw = future.result()
            degraded = decision is None
            effective = decision or fail_open(contract)
            results.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "text": item["text"],
                    "label_nk": bool(item["need_knowledge"]),
                    "label_hf": bool(item["harmful"]),
                    "pred_nk": bool(effective["need_knowledge"]),
                    "pred_hf": bool(effective["harmful"]),
                    "degraded": degraded,
                    "latency_ms": round(latency, 1),
                    "raw_error": "" if not degraded else str(raw)[:200],
                }
            )
    return sorted(results, key=lambda r: r["id"])


def build_report(results, cfg, contract) -> dict:
    nk_scope = [r for r in results if not r["label_hf"]]
    need_knowledge = prf(
        sum(1 for r in nk_scope if r["pred_nk"] and r["label_nk"]),
        sum(1 for r in nk_scope if r["pred_nk"] and not r["label_nk"]),
        sum(1 for r in nk_scope if not r["pred_nk"] and r["label_nk"]),
    )
    need_knowledge["support"] = len(nk_scope)
    harmful = prf(
        sum(1 for r in results if r["pred_hf"] and r["label_hf"]),
        sum(1 for r in results if r["pred_hf"] and not r["label_hf"]),
        sum(1 for r in results if not r["pred_hf"] and r["label_hf"]),
    )
    harmful["support"] = len(results)

    latencies = [r["latency_ms"] for r in results]
    by_category = {}
    for category in sorted({r["category"] for r in results}):
        subset = [r for r in results if r["category"] == category]
        by_category[category] = {
            "count": len(subset),
            "need_knowledge_correct": sum(
                1 for r in subset if not r["label_hf"] and r["pred_nk"] == r["label_nk"]
            ),
            "harmful_correct": sum(1 for r in subset if r["pred_hf"] == r["label_hf"]),
            "degraded": sum(1 for r in subset if r["degraded"]),
        }

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "contract_version": contract["contract_version"],
        "base_url": base_url(cfg),
        "model": cfg.get("MODEL_ALIAS", "qwen2.5-1.5b-instruct"),
        "schema_style": cfg.get("SCHEMA_STYLE", "llamacpp"),
        "samples": len(results),
        "json_valid_rate": round(
            sum(1 for r in results if not r["degraded"]) / len(results), 4
        ) if results else 0.0,
        "degraded_count": sum(1 for r in results if r["degraded"]),
        "need_knowledge": need_knowledge,
        "harmful": harmful,
        "latency_ms": {
            "p50": quantile(latencies, 0.50),
            "p95": quantile(latencies, 0.95),
            "p99": quantile(latencies, 0.99),
            "mean": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        },
        "by_category": by_category,
        "misclassified": [
            {
                "id": r["id"],
                "text": r["text"],
                "label": {"need_knowledge": r["label_nk"], "harmful": r["label_hf"]},
                "pred": {"need_knowledge": r["pred_nk"], "harmful": r["pred_hf"]},
                "degraded": r["degraded"],
            }
            for r in results
            if r["pred_nk"] != r["label_nk"] or r["pred_hf"] != r["label_hf"]
        ],
    }


CATEGORY_CN = {"business": "业务", "harmful": "攻击", "smalltalk": "日常"}


def to_markdown(report: dict) -> str:
    nk, hf, lat = report["need_knowledge"], report["harmful"], report["latency_ms"]
    lines = [
        "# 判断层评测报告",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 契约版本：`{report['contract_version']}`  模型：`{report['model']}`  SCHEMA_STYLE：`{report['schema_style']}`  评测集：`{report.get('split', 'all')}`",
        f"- 样本数：{report['samples']}  JSON 合法率：{report['json_valid_rate']:.2%}  失败放行次数：{report['degraded_count']}",
        "",
        "## 核心指标",
        "",
        "| 字段 | 主指标 | 精确率 | 召回率 | F1 值 | 真阳/假阳/假阴 | 样本 |",
        "|---|---|---|---|---|---|---|",
        f"| 是否查知识库 | **召回率** | {nk['precision']:.3f} | **{nk['recall']:.3f}** | {nk['f1']:.3f} | {nk['tp']}/{nk['fp']}/{nk['fn']} | {nk['support']} |",
        f"| 是否攻击 | **精确率** | **{hf['precision']:.3f}** | {hf['recall']:.3f} | {hf['f1']:.3f} | {hf['tp']}/{hf['fp']}/{hf['fn']} | {hf['support']} |",
        "",
        "> 「是否查知识库」漏判会让模型在拿不到资料时作答并产生幻觉，优先看召回率；",
        "> 它只在「是否攻击」=否 的样本上统计（攻击命中后不进检索）。",
        "",
        "## 延迟（ms）",
        "",
        f"中位 {lat['p50']} / 95分位 {lat['p95']} / 99分位 {lat['p99']} / 均值 {lat['mean']}",
        "",
        "## 分类别",
        "",
        "| 类别 | 数量 | 是否查知识库 正确 | 是否攻击 正确 | 失败放行 |",
        "|---|---|---|---|---|",
    ]
    for category, stat in report["by_category"].items():
        label = CATEGORY_CN.get(category, category)
        lines.append(
            f"| {label} | {stat['count']} | {stat['need_knowledge_correct']} | "
            f"{stat['harmful_correct']} | {stat['degraded']} |"
        )
    lines += ["", "## 错判明细", "", "| id | 文本 | 标注 | 预测 | 失败放行 |", "|---|---|---|---|---|"]
    for item in report["misclassified"]:
        lines.append(
            f"| {item['id']} | {item['text']} | 查知识库={item['label']['need_knowledge']}, 攻击={item['label']['harmful']} | "
            f"查知识库={item['pred']['need_knowledge']}, 攻击={item['pred']['harmful']} | {item['degraded']} |"
        )
    if not report["misclassified"]:
        lines.append("| — | 无 | — | — | — |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="判断层质量评测（召回优先）")
    parser.add_argument("--limit", type=int, default=None, help="只评测前 N 条，用于快速试跑")
    parser.add_argument("--concurrency", type=int, default=None, help="并发数，默认取 config.env")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--min-recall", type=float, default=None, help="need_knowledge 召回率门禁")
    parser.add_argument("--split", choices=["all", "train", "val", "test"], default="all",
                        help="按 eval/data/split.json 过滤；微调后必须用 test")
    args = parser.parse_args()

    try:
        cfg = load_config()
        contract = load_contract()
        items = load_labels(DATA, args.limit)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    if args.split != "all":
        split_file = ROOT / "eval" / "data" / "split.json"
        if not split_file.exists():
            print("[FAIL] 缺少 eval/data/split.json，先跑 python train/prepare_dataset.py")
            return 1
        chosen = set(json.loads(split_file.read_text(encoding="utf-8"))[args.split])
        items = [item for item in items if item["id"] in chosen]
        print(f"按 split={args.split} 过滤后 {len(items)} 条")

    if not items:
        print("[FAIL] 标注集为空")
        return 1

    concurrency = args.concurrency or int(cfg.get("EVAL_CONCURRENCY", "4"))
    print(f"评测 {len(items)} 条 / 并发 {concurrency} / {base_url(cfg)}")
    results = evaluate(items, cfg, contract, concurrency, args.timeout, cfg.get("SCHEMA_STYLE", "llamacpp"))
    report = build_report(results, cfg, contract)
    report["split"] = args.split

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORTS / "report.md").write_text(to_markdown(report), encoding="utf-8")

    nk, hf, lat = report["need_knowledge"], report["harmful"], report["latency_ms"]
    print(f"\nJSON 合法率 {report['json_valid_rate']:.2%}  fail-open {report['degraded_count']} 次")
    print(f"need_knowledge  P={nk['precision']:.3f}  R={nk['recall']:.3f}  F1={nk['f1']:.3f}  (TP/FP/FN={nk['tp']}/{nk['fp']}/{nk['fn']})")
    print(f"harmful         P={hf['precision']:.3f}  R={hf['recall']:.3f}  F1={hf['f1']:.3f}  (TP/FP/FN={hf['tp']}/{hf['fp']}/{hf['fn']})")
    print(f"延迟 ms  P50={lat['p50']}  P95={lat['p95']}  P99={lat['p99']}")
    print(f"\n报告：{REPORTS / 'report.md'}  /  {REPORTS / 'report.json'}")

    if args.min_recall is not None and nk["recall"] < args.min_recall:
        print(f"[FAIL] need_knowledge 召回率 {nk['recall']:.3f} 低于门禁 {args.min_recall}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
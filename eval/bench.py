"""并发延迟 / 吞吐压测，用于确定 -np（并行槽数）与找出并发拐点。

用法：
  python eval/bench.py
  python eval/bench.py --concurrency 1,2,4,8,16 --requests 40

结果写入 eval/reports/bench.json（不入库）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import (  # noqa: E402
    base_url,
    chat_completion,
    load_config,
    load_contract,
    quantile,
)

DATA = ROOT / "eval" / "data" / "labels.jsonl"
REPORTS = ROOT / "eval" / "reports"


def questions(limit: int) -> list[str]:
    texts = [
        json.loads(line)["text"]
        for line in DATA.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not texts:
        raise ValueError("标注集为空")
    return [texts[i % len(texts)] for i in range(limit)]


def run_level(cfg, contract, qs, concurrency, timeout, style) -> dict:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        started = time.perf_counter()
        futures = [
            pool.submit(chat_completion, cfg, contract, q, timeout=timeout, style=style)
            for q in qs
        ]
        outputs = [future.result() for future in futures]
        wall = time.perf_counter() - started
    latencies = [out[1] for out in outputs]
    errors = sum(1 for out in outputs if out[0] is None)
    return {
        "concurrency": concurrency,
        "requests": len(qs),
        "wall_s": round(wall, 2),
        "rps": round(len(qs) / wall, 2) if wall else 0.0,
        "p50_ms": quantile(latencies, 0.50),
        "p95_ms": quantile(latencies, 0.95),
        "p99_ms": quantile(latencies, 0.99),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="判断层并发压测")
    parser.add_argument("--concurrency", default="1,2,4,8,16", help="逗号分隔的并发档位")
    parser.add_argument("--requests", type=int, default=40, help="每档请求数")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--warmup", type=int, default=2, help="预热请求数")
    args = parser.parse_args()

    try:
        cfg = load_config()
        contract = load_contract()
        levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
        qs = questions(args.requests)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    style = cfg.get("SCHEMA_STYLE", "llamacpp")
    print(f"压测 {base_url(cfg)}  每档 {args.requests} 请求  档位 {levels}")
    if args.warmup:
        chat_completion(cfg, contract, qs[0], timeout=args.timeout, style=style)
        print("预热完成\n")

    rows = []
    header = f"{'并发':>6} | {'请求':>5} | {'总耗时s':>8} | {'req/s':>8} | {'P50':>8} | {'P95':>8} | {'P99':>8} | {'失败':>5}"
    print(header)
    print("-" * len(header))
    for level in levels:
        row = run_level(cfg, contract, qs, level, args.timeout, style)
        rows.append(row)
        print(
            f"{row['concurrency']:>6} | {row['requests']:>5} | {row['wall_s']:>8} | "
            f"{row['rps']:>8} | {row['p50_ms']:>8} | {row['p95_ms']:>8} | "
            f"{row['p99_ms']:>8} | {row['errors']:>5}"
        )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "base_url": base_url(cfg),
        "model": cfg.get("MODEL_ALIAS", "qwen2.5-1.5b-instruct"),
        "requests_per_level": args.requests,
        "levels": rows,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "bench.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n结果：{REPORTS / 'bench.json'}")
    print("解读：吞吐不再随并发线性增长、P95 明显抬升的那一档，就是 -np 的合理上限。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
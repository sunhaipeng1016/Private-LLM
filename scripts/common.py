"""共享工具：配置加载、契约加载、OpenAI 兼容请求、容错解析。

所有脚本请从仓库根目录运行。本模块同时被 scripts/ 与 eval/ 下的脚本导入。
判断层的任何异常都不应向调用方冒泡——统一由调用方按契约 fail-open。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.env"
CONTRACT_PATH = ROOT / "contract" / "v1.json"


def load_config(path: Path | None = None) -> dict[str, str]:
    """读取 config.env（KEY=VALUE，支持 # 注释与空行）。"""
    p = path or CONFIG_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"缺少 {p.name}：请先复制 config.env.example 为 config.env 并按本机情况填写"
        )
    cfg: dict[str, str] = {}
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        cfg[key.strip()] = value.strip()
    return cfg


def load_contract(path: Path | None = None) -> dict[str, Any]:
    p = path or CONTRACT_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def base_url(cfg: dict[str, str]) -> str:
    return cfg.get("EVAL_BASE_URL") or (
        f"http://{cfg.get('HOST', '127.0.0.1')}:{cfg.get('PORT', '8080')}/v1"
    )


def build_response_format(contract: dict[str, Any], style: str = "llamacpp") -> dict[str, Any]:
    """不同引擎对 response_format 的字段名不一致，见 contract/README.md。"""
    spec = contract["response_format"]["json_schema"]
    schema = spec["schema"]
    name = spec.get("name", "intent_decision")
    if style == "openai":
        return {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        }
    # llama.cpp：schema 直接放在 response_format 下
    return {"type": "json_schema", "schema": schema}


def chat_completion(
    cfg: dict[str, str],
    contract: dict[str, Any],
    question: str,
    *,
    timeout: float = 15.0,
    style: str | None = None,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, bool] | None, float, str]:
    """返回 (decision, latency_ms, raw_text)。失败时 decision 为 None，不抛异常。"""
    style = style or cfg.get("SCHEMA_STYLE", "llamacpp")
    url = base_url(cfg).rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg.get("API_KEY"):
        headers["Authorization"] = f"Bearer {cfg['API_KEY']}"

    sampling = contract.get("sampling", {})
    payload: dict[str, Any] = {
        "model": cfg.get("MODEL_ALIAS", "cs-judge"),
        "messages": [
            {"role": "system", "content": contract["system_prompt"]},
            {"role": "user", "content": question},
        ],
        "temperature": sampling.get("temperature", 0),
        "max_tokens": sampling.get("max_tokens", 32),
        "stream": False,
        "response_format": build_response_format(contract, style),
    }
    if extra:
        payload.update(extra)

    started = time.perf_counter()
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        elapsed = (time.perf_counter() - started) * 1000
        if resp.status_code != 200:
            return None, elapsed, f"HTTP {resp.status_code}: {resp.text[:300]}"
        raw = resp.json()["choices"][0]["message"]["content"]
        return parse_decision(raw), elapsed, raw
    except Exception as exc:  # noqa: BLE001 - 判断层必须 fail-open
        elapsed = (time.perf_counter() - started) * 1000
        return None, elapsed, f"{type(exc).__name__}: {exc}"


def parse_decision(raw: str | None) -> dict[str, bool] | None:
    """与业务侧 IntentGuardService.parse 同口径：取第一个 { 到最后一个 } 之间的内容。"""
    if not raw:
        return None
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        node = json.loads(raw[start : end + 1])
    except (ValueError, TypeError):
        return None
    if not isinstance(node, dict):
        return None
    need_knowledge = node.get("need_knowledge")
    harmful = node.get("harmful")
    if not isinstance(need_knowledge, bool) or not isinstance(harmful, bool):
        return None
    return {"need_knowledge": need_knowledge, "harmful": harmful}


def fail_open(contract: dict[str, Any]) -> dict[str, bool]:
    return dict(contract["decision_policy"]["fail_open_decision"])


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * q)))
    return round(ordered[idx], 1)

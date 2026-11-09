# 判断契约

`contract/` 下的 JSON 是 **Private-LLM 与调用方之间唯一的接口定义**。服务端脚本、评测集、训练数据都从同一份契约派生，避免出现「评测用的 prompt 和线上不一样」这类静默漂移。

## 契约包含什么

| 段 | 作用 |
|---|---|
| `transport` | OpenAI 兼容端点、默认地址、模型别名 |
| `system_prompt` | 判断器提示词**原文**（与业务侧 `IntentGuardService.CLASSIFY_PROMPT` 逐字一致） |
| `response_format` | 输出的 JSON Schema，用于约束解码 |
| `sampling` | `temperature=0`、`max_tokens=32`、非流式 —— 判断要确定性且短 |
| `labels` | 两个布尔字段的语义、拿不准时的取值、各自的主指标 |
| `decision_policy` | 误判不对称原则、fail-open 默认值、下游动作映射 |

## 版本规则

`contract_version` 用语义化版本。**以下任一变更都必须升版本并同步两端**：

- 改 `system_prompt` 任何一个字
- 增删 / 改名字段，或改 `required`
- 改标签语义（例如把「致谢」从 `false` 调到 `true`）
- 改采样参数或 fail-open 默认值

只改文档说明、新增评测样本、换后端引擎、换量化档位 —— 不升版本。

升级流程：新建 `v2.json`（保留 `v1.json` 不删），同步调用方常量与评测集标注口径，跑一遍 `eval/run_eval.py` 对比两版指标，再切换 `config.env` 指向的服务。

## 约束解码的两种请求格式

不同引擎 / 版本对 `response_format` 的字段名不一致，`scripts/common.py` 已做兼容，通过 `config.env` 的 `SCHEMA_STYLE` 切换：

| `SCHEMA_STYLE` | 请求体 | 适用 |
|---|---|---|
| `llamacpp`（默认） | `{"type":"json_schema","schema":{...}}` | llama.cpp `llama-server` |
| `openai` | `{"type":"json_schema","json_schema":{"name":"intent_decision","schema":{...}}}` | OpenAI / vLLM / SGLang 及部分新版 llama.cpp |

`scripts/smoke_test.py` 会校验返回是否为合法 JSON；若报「输出不是合法 JSON」，先切换 `SCHEMA_STYLE` 再重试。

> 约束解码**只保证形状，不保证内容正确**。模型可能返回结构完美但取值错误的 JSON，因此 `scripts/common.py` 保留容错解析，调用方仍应做业务校验。同时按 llama.cpp 的建议，prompt 里要自己描述期望结构 —— 本契约的 `system_prompt` 已经写了，不要删。

## 两条不可动摇的原则

1. **误判代价不对称**：`need_knowledge` 宁可多检索（无害），不可漏检索（幻觉）；`harmful` 只有明确判定才拦截。
2. **fail-open**：判断层是增强，不是主链路的前置门禁。任何异常都退化为 `{"need_knowledge":true,"harmful":false}`，照常检索、不拦截。

这两条来自业务侧 phase-11 的复盘，评测集与 `eval/run_eval.py` 的指标口径（`need_knowledge` 以召回率为先）都据此设计。

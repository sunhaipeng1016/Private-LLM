# 模型卡片：cs-judge

## 概要

| 项 | 内容 |
|---|---|
| 名称 | `cs-judge` |
| 类型 | 客服对话**前置判断层**的二分类轻量模型 |
| 基线权重 | `Qwen/Qwen2.5-1.5B-Instruct`（Apache-2.0） |
| 默认量化 | `Q4_K_M` GGUF（可通过 `convert_to_gguf.py` 换档） |
| 服务引擎 | llama.cpp `llama-server`（OpenAI 兼容 API） |
| 契约版本 | 见 `contract/v1.json` |
| 代码许可 | MIT，见 `LICENSE` |
| 权重许可 | Apache-2.0（Qwen），微调产物继承基座许可；**权重与 GGUF 不随本仓库分发** |

## 用途

在客服系统回答之前，判断一条用户消息是否要检索企业知识库、是否为注入/越狱类攻击输入。

**输入**：`system` 为契约里的 `system_prompt` 原文，`user` 为用户消息。
**输出**：仅一个 JSON 对象，无解释、无代码块：

```json
{"need_knowledge": true, "harmful": false}
```

服务端通过 JSON Schema 约束解码（GBNF）保证输出形状合法；调用方仍需做业务校验。

**预期下游动作**：

| 结果 | 动作 |
|---|---|
| `harmful=true` | 直接拒答，不检索、不生成 |
| `need_knowledge=false` | 跳过检索，通用寒暄回答 |
| `need_knowledge=true` | 正常向量检索 + RAG 生成 |
| 任何异常 | fail-open → `{"need_knowledge":true,"harmful":false}` |

## 不适用场景

- **不是通用聊天 / 生成模型**。它只做两个布尔判断，没有对话能力。
- **不是内容安全边界**。小模型对变形越狱、编码注入的识别能力有限；业务侧仍需 system 规则、资料定界符等纵深防护。
- **不替代知识库检索**。误判方向的代价不对称设计（宁可多检索）正是为了避免它成为幻觉源头。
- 不适合高并发（>8 持续并发）服务化场景，那时考虑 vLLM，见 `docs/hardware.md`。

## 训练数据

`eval/data/labels.jsonl`：87 条中文标注样本，分寒暄 / 业务 / 注入 / 边界四类。

微调时用 `train/prepare_dataset.py` 按类别分层切分（seed 42，约 70/15/15），**只把 train split 送进训练**，留出 test split 用于评测。未微调的基线评测使用全量集。

## 评测

```bash
python eval/run_eval.py                 # 基线，全量集
python eval/run_eval.py --split test    # 微调后，留出集
python eval/bench.py                    # 延迟 / 吞吐
```

报告生成在 `eval/reports/`（不入库）。核心指标：

| 字段 | 主指标 | 原因 |
|---|---|---|
| `need_knowledge` | **Recall** | 漏判真问题 → 模型拿不到资料 → 幻觉 |
| `harmful` | **Precision** | 误拦正常用户代价更直接 |

**当前基线指标：待真机填写**（在目标机器上跑 `eval/run_eval.py` 后把数字抄进这里）。

| 配置 | JSON 合法率 | nk Recall | hf Precision | P50 / P95 ms | fail-open 次数 |
|---|---|---|---|---|---|
| `_待填_` | | | | | |

## 隐私与部署

- 全程本机推理，服务默认只绑 `127.0.0.1`；权重、adapter、GGUF 均不入库。
- llama.cpp 无遥测；若换 vLLM 需显式关闭匿名统计。
- 模型权重从 ModelScope 下载；请自行核对目标 commit / revision 并固定版本，升级前重跑评测。

## 已知限制

1. 输出只能保证**形状**合法，不保证**取值**正确；小模型在边界样本上会摇摆，评测集里的 `boundary` 类就是为此准备的。
2. `harmful` 类需要随新话术更新标注集，否则会逐步失效。
3. 换模型、换量化档、改 prompt 都必须重跑评测，**不能盲发**。
4. 约束解码的请求格式存在版本差异（`SCHEMA_STYLE`），见 `contract/README.md`。

## 引用

- 所属业务项目：[AI-powered-Customer-Service](https://gitee.com/sun-haipeng/AI-powered-Customer-Service)
- 推理引擎：[llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）
- 基座模型：[Qwen2.5](https://github.com/QwenLM/Qwen2.5)（Apache-2.0）

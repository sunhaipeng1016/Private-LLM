# 使用与维护指南

[README.md](README.md) 的补充，汇总契约规则、配置、评测、微调与排错的操作细节。延迟、吞吐等结论以本机实测为准。

## 1. 接口契约

`contract-v1.json` 是唯一接口定义，服务端脚本与训练数据从中派生。

### 1.1 契约结构

| 段 | 作用 |
|---|---|
| `transport` | 端点、地址、模型别名 |
| `system_prompt` | 判断器提示词原文 |
| `response_format` | 输出 JSON Schema（约束解码） |
| `sampling` | `temperature=0`、`max_tokens=32` |
| `labels` | 字段语义与主指标 |
| `decision_policy` | fail-open 默认值与下游动作 |
| `change_policy` | 变更升版本约定 |

### 1.2 版本规则

以下变更必须升 `contract_version` 并重跑评测：改 `system_prompt` 任一字、增删字段或改 `required`、改标签语义、改采样参数或 fail-open 默认值。仅改文档、新增评测样本、换后端或量化档位不升版本。

### 1.3 约束解码请求格式

不同引擎 `response_format` 字段名不同，由 `SCHEMA_STYLE` 切换：

| `SCHEMA_STYLE` | 适用 |
|---|---|
| `llamacpp`（默认） | llama.cpp |
| `openai` | vLLM / SGLang / OpenAI 及部分新版 llama.cpp |

输出非法 JSON 时先切换 `SCHEMA_STYLE` 重试。约束解码只保证结构合法，不保证取值正确。

### 1.4 设计原则

1. **误判代价不对称**：`need_knowledge` 宁可多检索（无害）不可漏检索（幻觉）；`harmful` 仅在明确判定后拦截。
2. **fail-open**：服务不可用或输出无法解析时退化为 `{"need_knowledge":true,"harmful":false}`，判断层不阻塞正常问答。

## 2. 服务配置与启动

```bash
bash scripts/start.sh            # Windows: scripts/start.ps1
```

主要配置（`config.env`）：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `MODEL_GGUF` | `./models/qwen2.5-0.5b-instruct-q4_k_m.gguf` | 模型文件 |
| `MODEL_ALIAS` | `qwen2.5-0.5b-instruct` | 对外模型名 |
| `HOST` / `PORT` | `127.0.0.1` / `8088` | 监听地址/端口 |
| `CTX_SIZE` | `8192` | 需覆盖最长攻击样本并给 `-np` 每槽留空间 |
| `N_PARALLEL` | `4` | 并行槽数，用 `bench.py` 实测调整 |
| `N_GPU_LAYERS` | `0` | 0=纯 CPU，99=全部 offload 到 GPU |
| `API_KEY` | 空 | 跨机器访问务必设置 |
| `SCHEMA_STYLE` | `llamacpp` | 约束解码格式 |

`--jinja` 为固定启动参数，启用模型 chat template；老版本 llama.cpp 报 unknown argument 时删除该行，但需确认 chat template 仍生效。

### 两条模型获取路线

| | 路线 A：现成 GGUF | 路线 B：自行转换 |
|---|---|---|
| 命令 | `download_model.py --source gguf` | `--source hf` + `convert_to_gguf.py` |
| 需要源码 | 否 | 是（`setup_llama_cpp.py --with-source`） |
| 需要 torch | 否 | 是（`requirements-train.txt`） |
| 适用 | 快速体验、基线评测 | 微调后必须 |

### 换后端

任何提供 OpenAI 兼容 `/v1/chat/completions` 的引擎（Ollama `/v1`、vLLM、SGLang）均可替换：改 `EVAL_BASE_URL` 与 `MODEL_ALIAS`，必要时 `SCHEMA_STYLE` 切到 `openai`，重跑 `smoke_test.py` 与 `run_eval.py`。

## 3. 评测

```bash
python eval/run_eval.py                                # 全量
python eval/run_eval.py --limit 20 --concurrency 4     # 快速试跑
python eval/run_eval.py --split test                   # 微调后只评留出集
python eval/run_eval.py --min-recall 0.95              # CI 门禁
python eval/bench.py --concurrency 1,2,4,8,16 --requests 40
```

输出 `reports/report.md` / `report.json`（质量）、`reports/bench.json`（压测）。

指标口径：`need_knowledge` 以召回率、`harmful` 以精确率为主指标；请求失败或解析失败按 fail-open 计入，不跳过。

标注集 `data/eval/labels.jsonl` 由 `scripts/build_labels.py` 从 `data/raw/` 生成，共 16470 条；`split.json` 由 `prepare_dataset.py` 分层切分（seed 42）。扩充数据源需先核实许可后放入 `data/raw/` 重跑生成。

## 4. 微调

```bash
pip install -r requirements-train.txt && pip install llamafactory
python scripts/download_model.py --source hf          # 基座 -> ./models/base-0.5b
python scripts/setup_llama_cpp.py --with-source       # 导出 GGUF 需要

python train/prepare_dataset.py
#   -> data/train/cs_judge_train.json（仅 train split）、dataset_info.json、data/eval/split.json

llamafactory-cli train train/lora_sft.yaml
#   -> ./adapters/cs-judge-lora

python train/merge_and_export.py --adapter ./adapters/cs-judge-lora --quant Q4_K_M
#   -> ./models/finetuned-0.5b、./models/...-finetuned.gguf

# 改 config.env 的 MODEL_GGUF 指向微调版，重启后：
python eval/run_eval.py --split test
```

约束：

1. 微调后必须用 `--split test`，否则是拿训练数据自评。
2. `system_prompt` 不可修改（训练样本直接读契约原文）；改 prompt 须升版本并重跑数据生成。
3. 约 1.1 万条训练样本；loss 很快归零且测试集变差说明过拟合，应降 epoch 或补数据。

llama-server 也可用 `--lora ./adapters/cs-judge-lora.gguf` 挂载 adapter 做 A/B（需先 `convert_lora_to_gguf.py`），但合并导出更简单。

## 5. 排错

| 现象 | 处理 |
|---|---|
| 连不上 / `Connection refused` | 确认服务已启动、`HOST`/`PORT` 一致 |
| 输出不是合法 JSON | 切换 `SCHEMA_STYLE`（`llamacpp` ↔ `openai`） |
| 判断明显不合理 | 确认启用 `--jinja`；用 `run_eval.py` 评测 |
| 显存不足 | 换更小量化档或降低 `N_GPU_LAYERS` |
| 端口被占用 | 改 `PORT`，同步改 `EVAL_BASE_URL` |
| 缺 `convert_hf_to_gguf.py` | `setup_llama_cpp.py --with-source` |
| 需要 GPU offload | `--backend cuda` + `N_GPU_LAYERS=99` |
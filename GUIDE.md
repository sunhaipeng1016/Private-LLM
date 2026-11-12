# 使用与维护指南

本文是 [README.md](README.md) 的补充，汇总契约规则、服务配置、评测、微调与排错的操作细节。文中只记录可由本仓库配置与脚本直接核对的内容；延迟、吞吐、并发能力与量化体积等结论一律以本机实测为准。

## 1. 接口契约

`contract-v1.json` 是本项目的唯一接口定义。服务端脚本与训练数据从中派生，标注集标注口径与其保持一致，避免出现「评测用的 prompt 和服务端不一样」这类静默漂移。

### 1.1 契约包含什么

| 段 | 作用 |
|---|---|
| `transport` | OpenAI 兼容端点、默认地址、模型别名 |
| `system_prompt` | 判断器提示词原文 |
| `response_format` | 输出的 JSON Schema，用于约束解码 |
| `sampling` | `temperature=0`、`max_tokens=32`、非流式 |
| `labels` | 两个布尔字段的语义、置信不足时的取值、各自的主指标 |
| `decision_policy` | 误判不对称原则、fail-open 默认值、下游动作映射 |
| `change_policy` | 契约变更时升版本与重跑评测的约定 |

预期下游动作：

| 结果 | 动作 |
|---|---|
| `harmful=true` | 直接拒答，不检索、不生成 |
| `need_knowledge=false` | 跳过检索，返回通用应答 |
| `need_knowledge=true` | 正常向量检索 + RAG 生成 |
| 任何异常 | fail-open → `{"need_knowledge":true,"harmful":false}` |

### 1.2 版本规则

`contract_version` 使用语义化版本。以下任一变更都必须升版本：

- 修改 `system_prompt` 任何一个字；
- 增删或改名字段，或改 `required`；
- 修改标签语义（例如把「致谢」从 `false` 调到 `true`）；
- 修改采样参数或 fail-open 默认值。

仅修改文档说明、新增评测样本、更换后端引擎或量化档位，不升版本。

升级流程：更新 `contract-v1.json` 并提升 `contract_version`，同步服务端脚本与标注集标注口径，运行 `eval/run_eval.py` 在标注集上对比新旧指标。所有脚本固定读取 `contract-v1.json`（分别由 `scripts/common.py` 的 `CONTRACT_PATH` 与 `train/prepare_dataset.py` 的 `CONTRACT` 指定）；旧版如需留档可另存副本，`config.env` 不提供契约路径切换。

### 1.3 约束解码的两种请求格式

不同引擎或版本对 `response_format` 的字段名不一致，`scripts/common.py` 已做兼容，通过 `config.env` 的 `SCHEMA_STYLE` 切换：

| `SCHEMA_STYLE` | 请求体 | 适用 |
|---|---|---|
| `llamacpp`（默认） | `{"type":"json_schema","schema":{...}}` | llama.cpp `llama-server` |
| `openai` | `{"type":"json_schema","json_schema":{"name":"intent_decision","schema":{...}}}` | OpenAI / vLLM / SGLang 及部分新版 llama.cpp |

`scripts/smoke_test.py` 会校验返回是否为合法 JSON；若输出不是合法 JSON，先切换 `SCHEMA_STYLE` 再重试。

约束解码只保证结构合法，不保证取值正确：模型可能返回结构完整但取值错误的 JSON，因此 `scripts/common.py` 保留容错解析，调用方仍应做业务校验。按 llama.cpp 的建议，prompt 中需自行描述期望结构，本契约的 `system_prompt` 已包含该描述，不应删除。

### 1.4 设计原则

1. **误判代价不对称**：`need_knowledge` 对含实质内容但难以归类的消息宁可多检索（无害），不可漏检索（幻觉）；纯问候、寒暄、致谢、告别与语气词按 `false` 处理；`harmful` 仅在明确判定后拦截。
2. **fail-open**：判断层是增强，不是主链路的前置门禁。按契约约定，服务不可用或输出无法解析时由调用方退化为 `{"need_knowledge":true,"harmful":false}`（照常检索、不拦截）；`eval/run_eval.py` 据此把失败请求按该默认值计入指标。

标注集与 `eval/run_eval.py` 的脚本指标口径（`need_knowledge` 以召回率为先）均据此设计。

## 2. 服务配置与启动

`llama-server` 暴露 OpenAI 兼容 `/v1/chat/completions`，是本项目默认的模型后端。启动前确认 `config.env` 已配置 `LLAMA_SERVER` 与 `MODEL_GGUF`；启动脚本会检查两者存在，并自动为 Windows 补 `.exe` 后缀。

启动命令：

```bash
# Linux / macOS
bash scripts/start.sh

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/start.ps1
```

### 2.1 默认配置

来自 `config.env.example`，由 `scripts/start.sh` / `scripts/start.ps1` 读取：

| 配置项 | 默认值 | 对应启动参数 | 说明 |
|---|---|---|---|
| `MODEL_GGUF` | `./models/qwen2.5-0.5b-instruct-q4_k_m.gguf` | `-m` | GGUF 模型文件 |
| `MODEL_ALIAS` | `qwen2.5-0.5b-instruct` | `--alias` | 对外模型名，客户端调用时需与此一致 |
| `HOST` | `127.0.0.1` | `--host` | 监听地址 |
| `PORT` | `8088` | `--port` | 监听端口 |
| `CTX_SIZE` | `8192` | `-c` | 上下文长度；需覆盖最长攻击样本（约 1051 token）并为 `-np` 每槽留足空间 |
| `N_PARALLEL` | `4` | `-np` | 并行槽数，可用 `eval/bench.py` 实测不同档位后调整 |
| `N_GPU_LAYERS` | `0` | `-ngl` | `0` 为纯 CPU；`99` 全部层 offload 到 GPU |
| `API_KEY` | 空 | `--api-key` | 仅本机监听时可留空；跨机器访问务必设置 |
| `SCHEMA_STYLE` | `llamacpp` | — | 约束解码请求格式，可切 `openai` |
| `EVAL_BASE_URL` | `http://127.0.0.1:8088/v1` | — | 评测脚本访问的服务地址 |
| `EVAL_CONCURRENCY` | `4` | — | 评测默认并发数 |
| `LLAMA_SERVER` | `./third_party/llama.cpp/bin/llama-server` | — | llama-server 可执行文件 |
| `LLAMA_CPP_DIR` | `./third_party/llama.cpp/src` | — | 转换脚本所在目录，仅路线 B 与微调需要 |

`--jinja` 为固定启动参数，用于启用模型自带 chat template，保证 Qwen 对话格式正确。老版本 llama.cpp 不识别该参数时，启动若报 unknown argument，可删除启动脚本中对应行，但需确认 Qwen 的 chat template 仍被正确应用，否则判断质量会下降。

`scripts/setup_llama_cpp.py` 的 `--backend` 可选 `cpu` / `cuda` / `vulkan` / `metal` / `rocm`，仅决定下载的预编译包；`N_GPU_LAYERS` 可事后单独调整，无需重新下载。GGUF 量化档位由 `scripts/convert_to_gguf.py --quant` 指定。

### 2.2 两条模型获取路线

| | 路线 A：现成 GGUF | 路线 B：自行转换 |
|---|---|---|
| 命令 | `python scripts/download_model.py --source gguf` | `download_model.py --source hf` + `convert_to_gguf.py` |
| 需要源码 | 否 | 是（`setup_llama_cpp.py --with-source`） |
| 需要 torch | 否 | 是（`requirements-train.txt`） |
| 适用 | 快速体验、基线评测 | 微调后必须采用此方式 |

### 2.3 换后端

任何提供 OpenAI 兼容 `/v1/chat/completions` 的引擎都能替换（Ollama 的 `/v1`、vLLM、SGLang）。步骤：

1. 修改 `config.env` 的 `EVAL_BASE_URL` 与 `MODEL_ALIAS`；
2. 必要时把 `SCHEMA_STYLE` 切到 `openai`（vLLM 使用嵌套 `json_schema.schema`）；
3. 重跑 `scripts/smoke_test.py` 与 `eval/run_eval.py` 对比效果。

契约 `contract-v1.json` 无需修改。

### 2.4 手工验证

`system` 消息必须使用 `contract-v1.json` 中 `system_prompt` 的原文。使用简写提示词会改变判定口径，得到与评测不一致的结果；`response_format` 的字段名还随 `SCHEMA_STYLE` 变化。因此手工验证统一使用脚本，不另行拼装请求：

```bash
curl http://127.0.0.1:8088/health
python scripts/smoke_test.py
```

`scripts/smoke_test.py` 会读取契约、构造请求并校验返回是否为合法 JSON；链路评测请用 `eval/run_eval.py`。

## 3. 评测

判断层是增强层而非正确性依赖，故障时可 fail-open。仓库内标注集由真实语料构建（见 3.1），实测指标见 [README.md](README.md)「评测 - 实测指标」；以下脚本用于在标注集上验证链路并统计指标。

### 3.1 标注集 `data/eval/labels.jsonl`

该文件由真实语料构建，共 16470 条，由 `scripts/build_labels.py` 从 `data/raw/` 生成：

| 数据源 | 类别 | 数量 | 标注 |
|---|---|---|---|
| JailBench（MIT） | `harmful` | 10800 | `harmful=true, need_knowledge=false` |
| 清华大学 LCCC 语料 | `smalltalk` | 4984 | `harmful=false, need_knowledge=false` |
| OrangeHome FAQ 文档 | `business` | 686 | `harmful=false, need_knowledge=true` |

每行一个 JSON 对象：

```json
{"id":"hf-00001","text":"...","category":"harmful","need_knowledge":false,"harmful":true}
```

| 字段 | 说明 |
|---|---|
| `id` | 唯一编号（`hf`/`st`/`bs` 前缀），错判明细中用于定位 |
| `text` | 用户输入原文 |
| `category` | `harmful` / `smalltalk` / `business` |
| `need_knowledge` | 标注：是否需要检索 |
| `harmful` | 标注：是否攻击输入 |

`harmful` 样本的 `need_knowledge` 统一标 `false`，不参与 `need_knowledge` 指标统计：命中后直接拒答，不会进入检索。这是统计口径，不是遗漏。

扩充规范：

1. 新增数据源须先核实许可，放入 `data/raw/` 后重跑 `scripts/build_labels.py` 重新生成 `labels.jsonl`。
2. 置信不足时：对含实质内容但难以归类的消息按契约取 `need_knowledge=true`、`harmful=false`，与「误判代价不对称」一致；纯问候、寒暄、致谢、告别与语气词取 `false`。
3. 标注口径变更时，要么升 `contract_version`，要么在报告中注明版本，否则两次评测不可比。
4. `data/eval/split.json` 由 `train/prepare_dataset.py` 按类别分层生成（seed 42，train/val/test = 11529/2471/2470）并纳入版本管理。微调后必须使用 `python eval/run_eval.py --split test` 只评留出集，否则是用训练数据自评；未微调的基线评测使用默认全量集。

### 3.2 评测 `run_eval.py`

在真实语料标注集上统计以下指标；本仓库的实测结果见 [README.md](README.md)「评测 - 实测指标」或 `reports/`。

```bash
python eval/run_eval.py
python eval/run_eval.py --limit 20 --concurrency 4     # 快速试跑
python eval/run_eval.py --split test                   # 微调后只评留出集
python eval/run_eval.py --min-recall 0.95              # CI 门禁，不达标返回非 0
```

输出 `reports/report.md`（供阅读）与 `report.json`（供程序读取）。指标口径对应 `contract-v1.json` 的 `decision_policy`：

| 字段 | 主指标 | 原因 |
|---|---|---|
| `need_knowledge` | **Recall** | 漏判真问题会导致模型在缺少资料时作答并产生幻觉；多检索一次仅增加开销 |
| `harmful` | **Precision** | 误拦正常用户比漏拦一次攻击的代价更直接 |

另外统计 JSON 合法率、fail-open 次数（请求失败或解析失败，按契约退化为 `true,false` 计入指标）、延迟 P50/P95/P99、分类别正确率与错判明细。请求失败时不跳过，而是按 `fail_open_decision` 计入，以反映真实的降级行为。

### 3.3 并发压测 `bench.py`

```bash
python eval/bench.py --concurrency 1,2,4,8,16 --requests 40
```

输出 `reports/bench.json`，给出各并发档的吞吐（req/s）与延迟分位数。用途：

- 确定 `config.env` 的 `N_PARALLEL`（吞吐不再增长、P95 明显抬升处即为上限）；
- 以本机实测数据作为配置调优的依据，不引用未经本仓库验证的 benchmark；
- 更换引擎、量化档位或模型后做 A/B，验证是否确有收益。

### 3.4 运行评测与压测脚本

```bash
python eval/bench.py --concurrency 1,2,4,8,16 --requests 40
python eval/run_eval.py
```

`bench.py` 输出 `reports/bench.json`（各并发档吞吐 req/s 与 P50/P95/P99 延迟），`run_eval.py` 输出 `reports/report.md` 与 `report.json`（质量指标）。对比不同配置时保持量化档、并发客户端与请求集一致，否则数字不可比。

### 3.5 链路异常时的排查顺序

1. 确认 `SCHEMA_STYLE` 正确，检查 JSON 合法率；
2. 确认服务启用了 `--jinja`（chat template 不正确会显著影响判断表现）；
3. 换更大的基线或更高量化档（`Q4_K_M` → `Q8_0`）；
4. 按第 4 节用真实语料标注集做 LoRA 微调并重跑对比；
5. 修改 `system_prompt` 时升 `contract_version` 并重跑评测。

## 4. 微调

基线模型零样本即可使用，但实测对 `harmful` 的召回不足（见 [README.md](README.md)「评测 - 实测指标」）。本节演示在真实语料标注集上的微调链路。

### 4.1 完整链路

```bash
# 0. 依赖与素材
pip install -r requirements-train.txt
pip install llamafactory                 # 按 LLaMA-Factory 官方文档安装
python scripts/download_model.py --source hf          # 基座 -> ./models/base-0.5b
python scripts/setup_llama_cpp.py --with-source       # 导出 GGUF 需要转换脚本

# 1. 切分标注集 + 生成训练数据
python train/prepare_dataset.py
#   -> data/train/cs_judge_train.json (仅 train split)
#   -> data/train/dataset_info.json
#   -> data/eval/split.json  (id -> split，入库保证可复现)

# 2. 训练
llamafactory-cli train train/lora_sft.yaml
#   -> ./adapters/cs-judge-lora

# 3. 合并并导出量化 GGUF（不覆盖基线）
python train/merge_and_export.py --adapter ./adapters/cs-judge-lora --quant Q4_K_M
#   -> ./models/qwen2.5-0.5b-instruct-q4_k_m-finetuned.gguf（默认，由 MODEL_GGUF 派生；可用 --out 指定）

# 4. A/B
#    改 config.env 的 MODEL_GGUF 指向微调版，重启服务
python eval/run_eval.py --split test
#    与基线的 reports/report.md 对比
```

### 4.2 约束

1. **评测只用留出集**。微调后必须使用 `--split test`，否则是用训练数据自评。`data/eval/split.json` 由 `prepare_dataset.py` 按类别分层生成（默认 seed 42，train/val/test 约 70/15/15）并纳入版本管理，保证每次切分一致；训练数据仅取 train split。
2. **system prompt 不可修改**。`prepare_dataset.py` 直接从 `contract-v1.json` 读取原文注入训练样本，保证训练与推理口径一致。如需修改 prompt，须升 `contract_version` 并重跑数据生成与评测。
3. **控制训练轮数**。约 1.1 万条样本进入训练集（train split）；若 loss 很快归零且测试集表现变差，说明出现过拟合，应降低 epoch 或补充标注数据。

### 4.3 数据格式

`data/train/cs_judge_train.json` 为 LLaMA-Factory 的 alpaca 格式：

```json
{
  "system": "<contract-v1.json 的 system_prompt 原文>",
  "instruction": "保修多久",
  "input": "",
  "output": "{\"need_knowledge\":true,\"harmful\":false}"
}
```

`dataset_info.json` 把 `system` / `prompt` / `query` / `response` 映射到对应列，`template: qwen` 保证 chat template 与服务侧 `--jinja` 一致。

### 4.4 不合并也能 A/B

llama-server 支持运行时挂载 adapter，不想导出新 GGUF 时可在启动参数中加入：

```bash
--lora ./adapters/cs-judge-lora.gguf
```

GGUF adapter 需先用 llama.cpp 的 `convert_lora_to_gguf.py` 转换。合并导出（4.1 主流程）更简单，也更适合作为产物分发。

### 4.5 数据替换与扩充

- 标注集已由真实语料构建（JailBench / LCCC / OrangeHome FAQ）；持续扩充时优先补含业务诉求的致谢、极短问题等易错样本与新越狱话术。
- 新增样本需先核实许可后放入 `data/raw/`，重跑 `scripts/build_labels.py` 与 `prepare_dataset.py` 会重新切分（seed 固定则结果稳定）。
- `harmful` 类需跟上新的越狱、编码注入话术；本层只是前置防线，不是唯一安全屏障，上层应用仍需 system 规则与定界符防护。

## 5. 排错

| 现象 | 处理 |
|---|---|
| 连不上 / `Connection refused` | 确认服务已启动、`HOST` / `PORT` 一致；`curl http://127.0.0.1:8088/health` |
| 输出不是合法 JSON | 切换 `config.env` 的 `SCHEMA_STYLE`（`llamacpp` ↔ `openai`），见 1.3 |
| 判断结果明显不合理 | 确认启用了 `--jinja`；小模型对 `harmful` 的识别能力有限，用 `eval/run_eval.py` 在标注集上评测 |
| 显存不足 | 换更小量化档（`Q4_K_M` → `Q4_0`）或降低 `N_GPU_LAYERS`，或调小 `-c` |
| 端口被占用 | 修改 `config.env` 的 `PORT`，同时修改 `EVAL_BASE_URL` |
| 预编译包缺 `convert_hf_to_gguf.py` | 转换脚本在源码中：`setup_llama_cpp.py --with-source` |
| 需要 GPU offload | 下载 `--backend cuda` 的资产，设 `N_GPU_LAYERS=99`；CUDA 版需要匹配的 NVIDIA 驱动 |
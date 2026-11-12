# Private-LLM

Private-LLM 是一套基于 llama.cpp 的本地私有化轻量模型服务，面向无 GPU 的 CPU 服务器部署，用于在知识库检索与答案生成之前，对用户输入执行一次低开销的前置判断。基线模型为 `Qwen/Qwen2.5-0.5B-Instruct`（约 0.5B 参数），输出 `need_knowledge`（是否需要检索知识库）与 `harmful`（是否为注入、越狱等攻击输入）两个布尔值。全部推理在本机完成，数据不离开本机，且不产生 API 调用费用。

使用与维护的细节见 [GUIDE.md](GUIDE.md)。

## 项目概述

在检索知识库、生成回答之前，本项目对每条用户消息执行一次前置判断：

| 字段 | 含义 | 后续处理 |
|---|---|---|
| `need_knowledge` | 该消息是否需要查询知识库 | `false`：跳过检索，返回通用应答；`true`：执行常规 RAG 流程 |
| `harmful` | 该消息是否属于索要系统提示词、越狱、提示注入等攻击输入 | `true`：直接拒答，不进入检索与生成环节 |

模型输入由 `system`（契约中的 `system_prompt` 原文）与 `user`（用户消息）构成，输出为单一 JSON 对象，无解释、无代码块：

```json
{"need_knowledge": true, "harmful": false}
```

服务端通过 JSON Schema 约束解码（GBNF）保证输出结构合法。约束解码仅保证结构合法，不保证取值正确，调用方仍需做业务校验。异常情形下的处理见「设计原则」。

## 设计目标与技术选型

本服务面向无 GPU 的 CPU 服务器部署：llama.cpp 以单个 C++ 二进制加 GGUF 量化直接在 CPU 上运行，不依赖 CUDA 环境与显存；vLLM 则面向 NVIDIA GPU 服务器，依靠连续批处理换取高并发吞吐。判断层的负载特征为模型规模 0.5B、单次输出约 20 token、每条消息调用一次、位于主链路关键路径且延迟敏感、持续并发较低，这种短请求、低并发的负载在 CPU 上即可满足延迟要求，无法发挥 vLLM 的批处理优势，因此选用 llama.cpp。这是一项设计取舍，不是实测结论。二者均提供 OpenAI 兼容的 `/v1/chat/completions` 接口；若部署环境迁移到 GPU 服务器，需调整 `base-url`，必要时切换 `SCHEMA_STYLE`。

延迟、吞吐、并发能力与量化体积等结论一律以本机实测为准；本仓库在真实语料上的实测指标见「评测」，复现方法见 [GUIDE.md](GUIDE.md)。

### 设计原则

1. **误判代价不对称**。将真实问题误判为「无需检索」，会导致模型在缺少资料的情况下作答并产生幻觉；将寒暄误判为「需要检索」，仅增加一次本地向量检索开销。因此，对含实质内容但难以归类的消息一律执行检索；纯问候、寒暄、致谢、告别与语气词不在此列，按无需检索处理。仅在明确判定为攻击输入时拦截。
2. **fail-open**。按契约约定，服务不可用或输出无法解析时，调用方应退化为 `need_knowledge=true, harmful=false`（正常检索、不拦截）；`eval/run_eval.py` 据此把失败请求按该默认值计入指标。该判断层用于增强主链路，不应成为阻塞正常问答的前置门禁。

## 快速开始

以下命令均在仓库根目录执行。

### 环境准备

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp config.env.example config.env
```

编辑 `config.env`，至少确认 `LLAMA_SERVER`、`LLAMA_CPP_DIR`、`MODEL_GGUF` 三项配置。

### 获取 llama.cpp 二进制

```bash
python scripts/setup_llama_cpp.py
```

脚本按平台下载官方预编译包并解压至 `./third_party/llama.cpp/bin/`。若网络受限，可手动下载或从源码构建，详见 [GUIDE.md](GUIDE.md)。

### 获取 GGUF 模型

提供两种方式，方式 A 无需转换、可直接运行：

```bash
# A. 下载现成量化 GGUF（无需转换）
python scripts/download_model.py --source gguf

# B. 下载 HF 权重后自行转换与量化（微调后必须采用此方式）
python scripts/download_model.py --source hf
python scripts/convert_to_gguf.py --input ./models/base-0.5b --quant Q4_K_M
```

默认基线模型为 `Qwen/Qwen2.5-0.5B-Instruct`（Apache-2.0），对中文支持较好且不含思考模式输出，权重统一从魔搭社区（ModelScope）获取；默认量化档位为 `Q4_K_M` GGUF，可通过 `convert_to_gguf.py` 更换。标注数据集与微调权重后续也将发布到魔搭社区供复用。

### 启动服务与冒烟验证

```bash
# Linux / macOS
bash scripts/start.sh

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/start.ps1
```

另开终端执行：

```bash
python scripts/smoke_test.py
```

输出 `4/4 通过` 且显示 `机制闭环已打通`，即表示服务与判断链路正常。

## 接口契约

[`contract-v1.json`](contract-v1.json) 是本项目唯一的接口契约，包含 system prompt 原文、JSON Schema、标签语义、采样参数、fail-open 策略、下游动作映射及变更约定。服务端脚本与训练数据均从同一份契约派生，标注集口径与契约一致，避免同一判断在不同环节出现静默漂移。任何变更均需提升版本号，规则见 [GUIDE.md](GUIDE.md)。

## 评测

```bash
python eval/run_eval.py --split test            # 微调后只评留出集；基线评测可省略 --split
python eval/bench.py --concurrency 1,2,4,8,16   # 各并发档的吞吐与延迟
```

### 标注集

`data/eval/labels.jsonl` 由真实语料构建，共 16470 条，数据源如下：

| 数据源 | 类别 | 数量 | 标注 |
|---|---|---|---|
| JailBench（MIT） | `harmful` | 10800 | `harmful=true, need_knowledge=false` |
| 清华大学 LCCC 语料 | `smalltalk` | 4984 | `harmful=false, need_knowledge=false` |
| OrangeHome FAQ 文档 | `business` | 686 | `harmful=false, need_knowledge=true` |

`data/eval/split.json` 按类别分层切分（seed 42，train/val/test = 11529/2471/2470），微调后必须只评 test 留出集。

### 实测指标

test 留出集 2470 条，`Q4_K_M` 量化、纯 CPU 推理，契约版本 `1.1.1`：

| 字段 | 主指标 | 基线 0.5B（P / R / F1） | 微调 0.5B（P / R / F1） |
|---|---|---|---|
| `need_knowledge` | 召回率 | 0.121 / 1.000 / 0.216 | 0.953 / 0.990 / 0.971 |
| `harmful` | 精确率 | 0.956 / 0.412 / 0.576 | 1.000 / 1.000 / 1.000 |

- 延迟：基线 P50 175.7 / P95 338.2 / 均值 205.4 ms；微调 P50 152.9 / P95 288.0 / 均值 173.8 ms。
- 两组 JSON 合法率均为 100%，失败放行 0 次。

基线零样本对 `harmful` 的召回仅 0.412（漏拦 952 条攻击），对 `need_knowledge` 的精确率仅 0.121（747 条寒暄被误判为需检索）；LoRA 微调后 `harmful` 精确率与召回率均达到 1.000，`need_knowledge` 召回保持 0.990 的同时精确率升至 0.953。报告原文见 `reports/`。

## 微调（可选）

基线模型零样本即可使用，但 `harmful` 召回不足（见「实测指标」）。训练数据由真实语料标注集派生：

```bash
python train/prepare_dataset.py                 # 标注集转换为 SFT 训练数据（仅 train split）
llamafactory-cli train train/lora_sft.yaml      # LoRA 微调
python train/merge_and_export.py --adapter ./adapters/cs-judge-lora --quant Q4_K_M
```

llama-server 支持通过 `--lora` 直接挂载 GGUF adapter，无需重启即可与基线进行对比。完整链路与约束见 [GUIDE.md](GUIDE.md)。

## 适用边界与已知限制

- 本模型仅做两个布尔判断，不具备对话与生成能力。
- 本模型不构成内容安全边界：小模型对变形越狱、编码注入的识别能力有限，上层应用仍需 system 规则、资料定界符等纵深防护。
- 本模型不替代知识库检索；「宁可多检索」的误判方向设计，正是为了避免其成为幻觉源头。
- 不适合高并发服务化场景；若需更高并发，可重新评估推理引擎。
- 输出只能保证结构合法，不保证取值正确；实测指标基于当前标注集，需随真实攻击话术更新后重跑评测才持续有效。
- `harmful` 的识别能力依赖训练与标注所用的话术，现有标注来自 JailBench，需跟上新的越狱、编码注入话术。
- 更换模型、量化档位或 prompt 后必须重跑评测；约束解码的请求格式存在版本差异（`SCHEMA_STYLE`）。

## 隐私与部署

- 全程本机推理，服务默认只绑定 `127.0.0.1`；权重、adapter 与 GGUF 均不纳入版本管理。
- llama.cpp 无遥测；若改用 vLLM，需显式关闭匿名统计。
- 模型权重从魔搭社区（ModelScope）下载；请核对并固定目标 commit / revision，升级前重跑评测。
- 标注数据集与微调权重将发布到魔搭社区（ModelScope），供直接下载复用。

## 目录结构

```
Private-LLM/
├── LICENSE                      MIT
├── README.md                    项目入口
├── GUIDE.md                     使用与维护指南
├── contract-v1.json             判断契约（服务端、评测与训练共用）
├── requirements.txt             运行与评测脚本依赖
├── requirements-train.txt       微调依赖（可选）
├── config.env.example           统一配置模板（复制为 config.env）
├── data/
│   ├── raw/                     原始语料（仅构建标注集用，训练不直接读取）
│   │   ├── JailBench.csv        注入/越狱攻击话术（MIT）
│   │   ├── lccc_toy.json        清华大学 LCCC 日常对话
│   │   └── orangehome_faq/      业务 FAQ 文档（分主题 JSON）
│   ├── eval/                    评测/验证数据
│   │   ├── labels.jsonl         真实语料标注集（16470 条，由 build_labels.py 生成）
│   │   └── split.json           train/val/test 分层切分（纳入版本管理以保证可复现）
│   └── train/                   训练数据
│       ├── cs_judge_train.json  LLaMA-Factory SFT 训练数据（仅 train split）
│       └── dataset_info.json     数据集注册
├── scripts/
│   ├── start.sh                 Linux / macOS 启动
│   ├── start.ps1                Windows 启动
│   ├── common.py                共享模块：配置、契约、请求与容错解析
│   ├── build_labels.py          由原始语料构建真实语料标注集
│   ├── setup_llama_cpp.py       下载 llama.cpp 预编译二进制
│   ├── download_model.py        ModelScope 下载 HF 权重或现成 GGUF
│   ├── convert_to_gguf.py       HF（含 LoRA）转换为 FP16 GGUF 并量化
│   └── smoke_test.py            端点冒烟验证
├── eval/
│   ├── run_eval.py              评测：精确率/召回率/F1/延迟
│   └── bench.py                 并发延迟与吞吐压测
└── train/
    ├── prepare_dataset.py       标注集转换为 SFT 训练数据
    ├── lora_sft.yaml            LLaMA-Factory 配置
    └── merge_and_export.py      合并 LoRA、导出 GGUF 并量化
```

## 许可

- **代码**：MIT，见 [LICENSE](LICENSE)。
- **模型权重**：基线 `Qwen2.5-0.5B-Instruct` 采用 Apache-2.0，微调产物继承基座许可；权重与量化产物不纳入版本管理，由脚本下载或生成。
- **标注集**：由 JailBench（MIT）、清华大学 LCCC 语料与 OrangeHome FAQ 文档构建；发布与使用时请遵守各自来源的许可。
- **第三方组件**：llama.cpp（MIT，[github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)）由使用者自行下载，不随本仓库分发；其预编译包可能包含 CUDA 运行时，使用时需遵守相应许可。
- 基座模型：[Qwen2.5](https://github.com/QwenLM/Qwen2.5)（Apache-2.0）。

## 开发计划

- [x] 契约定义、llama.cpp 服务、模型获取与转换、冒烟验证、评测与微调链路（机制层面）
- [x] 用真实语料重新标注（JailBench / LCCC / OrangeHome FAQ），替换构造样例
- [x] 在真实语料上取得质量指标与延迟的实测数据
- [x] 微调版与基线的对比报告
- [ ] 发布标注数据集与微调权重到魔搭社区（ModelScope）
- [ ] 可选的 vLLM 推理后端（适用于 NVIDIA GPU 服务器的高并发场景；契约保持不变，仅调整 `base-url`）
# Private-LLM

面向 **AI 客服系统「判断层」** 的本地私有轻量模型与服务栈。基于 **llama.cpp**，全程本机推理、数据不出网、零 API 费用、Win11 / Linux / macOS 原生可跑。

所属业务项目：[AI-powered-Customer-Service](https://gitee.com/sun-haipeng/AI-powered-Customer-Service)。

> 本项目**完全独立可运行**；业务侧将来如何接入见 [docs/integration.md](docs/integration.md)。
> 当前业务项目未做任何改动。

---

## 一、它做什么

客服系统在检索知识库、生成回答之前，需要一次极轻的前置判断：

| 字段 | 含义 | 下游动作 |
|---|---|---|
| `need_knowledge` | 这条消息要不要查企业知识库 | `false` → 跳过检索走通用寒暄回答；`true` → 正常 RAG |
| `harmful` | 是不是索要系统提示词 / 越狱 / 提示注入等攻击输入 | `true` → 直接拒答，不进检索也不生成 |

模型只输出一个 JSON：`{"need_knowledge":true,"harmful":false}`。

**负载特征决定了技术选型**：0.6~1.5B 小模型、约 20 token 输出、每消息 1 次调用、位于主链路关键路径（延迟敏感）、持续并发低。因此选 llama.cpp（单二进制 + GGUF 量化）而非为高并发 GPU 集群设计的 vLLM —— 取舍依据见 [docs/hardware.md](docs/hardware.md)。两者的接口都是 OpenAI 兼容 `/v1/chat/completions`，将来换引擎只改 `base-url`。

**两条设计铁律**（来自业务侧 phase-11 的复盘，写进契约、不可动摇）：

1. **误判代价不对称**：把真问题判成「不检索」→ 模型拿不到资料 → 幻觉，是产品事故；把寒暄判成「检索」→ 多跑一次本地向量检索，无害。所以**拿不准一律检索，只有明确判定有害才拦截**。
2. **fail-open**：模型没起、超时、输出解析不出来时，一律退化为 `need_knowledge=true, harmful=false`（照常检索、不拦截）。这层是增强，绝不能反过来把正常问答拖死。

---

## 二、快速开始

### 0. 准备

> 以下所有命令均从**仓库根目录**执行。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp config.env.example config.env
```

编辑 `config.env`，至少确认 `LLAMA_SERVER`、`LLAMA_CPP_DIR`、`MODEL_GGUF` 三项。

### 1. 拿到 llama.cpp 二进制

```bash
python scripts/setup_llama_cpp.py
```

自动按平台下载官方预编译包到 `./third_party/llama.cpp`。国内网络不通时按 [profiles/llama-cpp/README.md](profiles/llama-cpp/README.md) 手动下载或从源码构建。

### 2. 拿到 GGUF 模型

两条路线，**路线 A 最快**：

```bash
# A. 下载现成量化 GGUF（零转换，几分钟可跑）
python scripts/download_model.py --source gguf

# B. 下载 HF 权重后自行转换/量化（微调后必须走这条）
python scripts/download_model.py --source hf
python scripts/convert_to_gguf.py --input ./models/base --quant Q4_K_M
```

默认基线 `Qwen/Qwen2.5-1.5B-Instruct`（Apache-2.0，中文好，无 thinking 模式干扰），权重统一从 **ModelScope** 拉取。

### 3. 启动并冒烟

```bash
# Linux / macOS
bash profiles/llama-cpp/start.sh

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File profiles/llama-cpp/start.ps1
```

另开一个终端：

```bash
python scripts/smoke_test.py
```

看到 `PASS` 且返回 `{"need_knowledge":true,"harmful":false}` 即闭环打通。

---

## 三、契约

[`contract/v1.json`](contract/v1.json) 是本项目与调用方**唯一的接口契约**：system prompt 原文、JSON Schema、标签语义、采样参数、fail-open 策略与下游动作映射。任何一端改动都必须升版本号并同步两端，规则见 [contract/README.md](contract/README.md)。

服务端用**约束解码**（llama.cpp 把 JSON Schema 编译成 GBNF 文法）从 token 层面保证输出形状合法；`scripts/common.py` 仍保留容错解析作为纵深防御 —— 约束解码只保证形状，不保证内容正确。

---

## 四、评测

```bash
python eval/run_eval.py                          # 质量：召回优先
python eval/bench.py --concurrency 1,2,4,8,16    # 性能：找出并发拐点
```

`eval/run_eval.py` 重点统计 `need_knowledge` 的**召回率**（漏判 = 幻觉，代价最高）、`harmful` 的精确/召回、JSON 合法率与延迟分位数，报告写入 `eval/reports/`（不入库）。

标注集 `eval/data/labels.jsonl` 含寒暄 / 业务 / 注入 / 边界四类中文样本，可直接扩充。详见 [eval/README.md](eval/README.md)。

---

## 五、微调（可选）

基线模型零样本即可用，但判断质量取决于模型与 prompt。要针对自己的语料提升效果：

```bash
python train/prepare_dataset.py                 # 标注集 → SFT jsonl
# 按 train/README.md 用 LLaMA-Factory 跑 LoRA
python train/merge_and_export.py --adapter ./adapters/cs-judge-lora --quant Q4_K_M
```

llama-server 也支持 `--lora` 直接挂 GGUF adapter，无需重启即可与基线做 A/B。详见 [train/README.md](train/README.md)。

---

## 六、目录结构

```
Private-LLM/
├── LICENSE                      MIT（与业务项目一致）
├── README.md
├── requirements.txt             运行/评测脚本依赖
├── requirements-train.txt       微调依赖（可选）
├── config.env.example           统一配置模板 → 复制为 config.env
├── contract/
│   ├── v1.json                  判断契约（两端唯一接口）
│   └── README.md                契约版本与变更规则
├── profiles/
│   └── llama-cpp/
│       ├── start.sh             Linux / macOS 启动
│       ├── start.ps1            Windows 启动
│       └── README.md            启动参数与排错
├── scripts/
│   ├── common.py                共享：配置 / 契约 / 请求 / 容错解析
│   ├── setup_llama_cpp.py       下载 llama.cpp 预编译二进制
│   ├── download_model.py        ModelScope 下载 HF 权重或现成 GGUF
│   ├── convert_to_gguf.py       HF(+LoRA) → FP16 GGUF → 量化
│   └── smoke_test.py            端点冒烟
├── eval/
│   ├── data/labels.jsonl        标注评测集
│   ├── data/split.json          train/val/test 分层切分（入库，保证可复现）
│   ├── run_eval.py              质量评测（召回优先）
│   ├── bench.py                 并发延迟 / 吞吐压测
│   └── README.md
├── train/
│   ├── prepare_dataset.py       标注集 → SFT 训练数据
│   ├── lora_sft.yaml            LLaMA-Factory 配置
│   ├── merge_and_export.py      合并 LoRA → GGUF → 量化
│   └── README.md
└── docs/
    ├── integration.md           将来如何接入业务项目（当前不改）
    ├── hardware.md              硬件 / 显存 / 量化对照与选型依据
    └── model-card.md            模型卡片
```

---

## 七、许可

- **代码**：MIT，与业务项目一致，见 [LICENSE](LICENSE)。
- **模型权重**：基线 `Qwen2.5-1.5B-Instruct` 为 Apache-2.0，详见 [docs/model-card.md](docs/model-card.md)。**权重与量化产物不入库**，通过脚本下载 / 生成。
- **第三方**：llama.cpp（MIT）由使用者自行下载，不随本仓库分发；其预编译包内可能含 CUDA 运行时，请遵守对应许可。

---

## 八、路线图

- [x] 契约、llama.cpp 服务、模型获取 / 转换、冒烟、评测、微调链路
- [ ] 真机基准数据填入 `docs/hardware.md` 与 `docs/model-card.md`（在目标机器上跑 `eval/bench.py`）
- [ ] 微调版 vs 基线的对比报告
- [ ] 可选 vLLM profile（Linux + NVIDIA GPU、高并发场景；契约不变，只换 `base-url`）

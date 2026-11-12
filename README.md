# Private-LLM

<p align="center">
  <img src="logo.png" alt="Private-LLM Logo" width="160" />
</p>

基于 llama.cpp 的本地私有化轻量模型服务，面向无 GPU 的 CPU 服务器，在知识库检索与答案生成前对用户输入做一次前置判断。基线模型为 `Qwen/Qwen2.5-0.5B-Instruct`（Apache-2.0），输出两个布尔值，全程本机推理、无 API 调用。

| 字段 | 含义 | 后续处理 |
|---|---|---|
| `need_knowledge` | 是否需要检索知识库 | `false`：跳过检索返回通用应答；`true`：执行 RAG |
| `harmful` | 是否为越狱、提示注入等攻击输入 | `true`：直接拒答 |

输出为单一 JSON 对象，服务端通过 JSON Schema 约束解码保证结构合法：

```json
{"need_knowledge": true, "harmful": false}
```

使用与维护细节见 [GUIDE.md](GUIDE.md)。

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp config.env.example config.env                    # 按本机情况编辑

python scripts/setup_llama_cpp.py                   # 下载 llama.cpp 预编译二进制
python scripts/download_model.py --source gguf      # 下载现成量化 GGUF

bash scripts/start.sh                               # Windows: scripts/start.ps1
python scripts/smoke_test.py                        # 期望输出 4/4 通过
```

## 接口契约

[`contract-v1.json`](contract-v1.json) 是唯一契约，包含 system prompt、JSON Schema、采样参数与 fail-open 策略，服务端与训练数据均从中派生。变更须升版本并重跑评测（规则见 [GUIDE.md](GUIDE.md)）。

核心原则：`need_knowledge` 以召回率为先（漏判真问题会导致幻觉），`harmful` 以精确率为先（误拦正常用户代价更直接）；服务不可用或输出无法解析时 fail-open，退化为 `{"need_knowledge":true,"harmful":false}`。

## 评测

```bash
python eval/run_eval.py --split test            # 微调后只评留出集；基线可省略 --split
python eval/bench.py --concurrency 1,2,4,8,16   # 并发吞吐与延迟
```

标注集 `data/eval/labels.jsonl` 由真实语料构建（JailBench / LCCC / OrangeHome FAQ，共 16470 条）。test 留出集 2470 条、`Q4_K_M` 量化、纯 CPU、契约 `1.1.1`：

| 字段 | 主指标 | 基线（P / R / F1） | 微调（P / R / F1） |
|---|---|---|---|
| `need_knowledge` | 召回率 | 0.121 / 1.000 / 0.216 | 0.953 / 0.990 / 0.971 |
| `harmful` | 精确率 | 0.956 / 0.412 / 0.576 | 1.000 / 1.000 / 1.000 |

基线对 `harmful` 召回仅 0.412，对 `need_knowledge` 精确率仅 0.121；LoRA 微调后两字段均接近满分。微调版延迟 P50 152.9 / P95 288.0 ms。报告原文见 `reports/`。

## 微调

```bash
python train/prepare_dataset.py                 # 标注集 -> SFT 训练数据（仅 train split）
llamafactory-cli train train/lora_sft.yaml      # LoRA 微调
python train/merge_and_export.py --adapter ./adapters/cs-judge-lora --quant Q4_K_M
#   合并 -> ./models/finetuned-0.5b，再导出 -> ./models/...-finetuned.gguf
```

## 魔搭发布

| 资产 | 仓库 | 内容 |
|---|---|---|
| 微调模型 | [sunhaipeng/cs-judge-0.5b](https://www.modelscope.cn/models/sunhaipeng/cs-judge-0.5b) | 微调完整权重（HF）与量化 GGUF |
| 数据集 | [sunhaipeng/cs-judge-dataset](https://www.modelscope.cn/datasets/sunhaipeng/cs-judge-dataset) | 标注集、切分表与训练数据 |

## 目录结构

```
Private-LLM/
├── contract-v1.json             判断契约（服务端/评测/训练共用）
├── config.env.example           配置模板（复制为 config.env）
├── data/
│   ├── raw/                     原始语料
│   ├── eval/                    labels.jsonl 标注集、split.json 切分表
│   └── train/                   LLaMA-Factory 训练数据
├── models/                      模型权重（不入库，脚本下载/生成）
├── scripts/                     获取模型、转换、启动、冒烟等脚本
├── eval/                        run_eval.py 评测、bench.py 压测
└── train/                       prepare_dataset.py、lora_sft.yaml、merge_and_export.py
```

## 已知限制

本模型仅做两个布尔判断，不具备对话与生成能力；小模型对变形越狱、编码注入的识别有限，不构成内容安全边界，上层仍需 system 规则与资料定界符等纵深防护。

## 许可

- **代码**：MIT（[LICENSE](LICENSE)）。
- **模型**：基线 Qwen2.5-0.5B-Instruct 为 Apache-2.0，微调产物继承基座许可。
- **标注集**：由 JailBench（MIT）、清华大学 LCCC、OrangeHome FAQ 构建，请遵守各自来源许可。
- **第三方**：llama.cpp（MIT）由使用者自行下载，不随本仓库分发。
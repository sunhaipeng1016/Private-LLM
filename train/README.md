# LoRA 微调

基线模型零样本即可用。**判断质量完全取决于模型与 prompt**，所以要么接受基线效果，要么用自己的语料微调 —— 但必须能用同一套评测证明「确实变好了」，否则不要发版。

## 完整链路

```bash
# 0. 依赖与素材
pip install -r requirements-train.txt
pip install llamafactory                 # 按 LLaMA-Factory 官方文档安装
python scripts/download_model.py --source hf          # 基座 -> ./models/base
python scripts/setup_llama_cpp.py --with-source       # 导出 GGUF 需要转换脚本

# 1. 切分标注集 + 生成训练数据
python train/prepare_dataset.py
#   -> train/data/cs_judge_train.json (仅 train split)
#   -> train/data/dataset_info.json
#   -> eval/data/split.json  (id -> split，入库保证可复现)

# 2. 训练
llamafactory-cli train train/lora_sft.yaml
#   -> ./adapters/cs-judge-lora

# 3. 合并并导出量化 GGUF（不覆盖基线）
python train/merge_and_export.py --adapter ./adapters/cs-judge-lora --quant Q4_K_M
#   -> ./models/cs-judge-finetuned-q4_k_m.gguf

# 4. A/B
#    改 config.env 的 MODEL_GGUF 指向微调版，重启服务
python eval/run_eval.py --split test
#    与基线的 eval/reports/report.md 对比
```

## 三条硬规矩

1. **评测只用留出集**。微调后必须 `--split test`，否则是拿训练数据自评。`eval/data/split.json` 由 `prepare_dataset.py` 按类别分层生成并入库，保证每次切分一致。
2. **system prompt 不能改**。`prepare_dataset.py` 直接从 `contract/v1.json` 读取原文注入训练样本，保证训练与推理口径一致。要改 prompt 就升 `contract_version`，并重跑数据生成 + 评测。
3. **样本少，别练太久**。当前标注集约 60 条进训练集，`num_train_epochs: 3` 已偏多；若 loss 很快归零且测试集变差，就是背答案了，降到 1~2 轮或先补标注数据。

## 数据格式

`train/data/cs_judge_train.json` 是 LLaMA-Factory 的 alpaca 格式：

```json
{
  "system": "<contract/v1.json 的 system_prompt 原文>",
  "instruction": "保修多久",
  "input": "",
  "output": "{\"need_knowledge\":true,\"harmful\":false}"
}
```

`dataset_info.json` 把 `system` / `prompt` / `query` / `response` 映射到对应列，`template: qwen` 保证 chat template 与服务侧 `--jinja` 一致。

## 不合并也能 A/B

llama-server 支持运行时挂 adapter，不想导出新 GGUF 时可以在启动参数里加：

```bash
--lora ./adapters/cs-judge-lora.gguf
```

GGUF adapter 需先用 llama.cpp 的 `convert_lora_to_gguf.py` 转换。合并导出（本页主流程）更简单，也更适合作为开源产物分发。

## 扩充标注集的建议

- 优先补 `boundary` 类（含业务诉求的致谢、极短问题），这是基线最容易错的地方。
- 新增样本写清 `note`，重跑 `prepare_dataset.py` 会重新切分（seed 固定则结果稳定）。
- `attack` 类要跟上新的越狱话术，但记住：**这层只是前置防线，不是唯一安全屏障**，业务侧仍有 system 规则与定界符防护。

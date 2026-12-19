---
title: Private-LLM CS Judge
emoji: ⚖️
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# Private-LLM CS Judge

基于 Qwen2.5-0.5B-Instruct 微调的客服意图前置判断模型（GGUF Q4_K_M）。

- 输出：`need_knowledge`（是否需要检索知识库）+ `harmful`（是否攻击输入）
- 模型在启动时从魔搭 ModelScope 下载（约 397MB），首次启动需等待
- 接口契约见主仓库 contract-v1.json（版本 1.1.1）

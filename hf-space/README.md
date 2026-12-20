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

基于 Qwen2.5-0.5B-Instruct 微调的客服意图前置判断模型。

- 输出：`need_knowledge`（是否需要检索知识库）+ `harmful`（是否攻击输入）
- 需要将 Space 硬件设为 ZeroGPU；每次推理通过 `@spaces.GPU` 申请 GPU
- 模型在启动时从魔搭 ModelScope 下载完整权重（约 1GB），首次启动需等待
- GPU 推理使用 ZeroGPU 配额；Space 空闲时会休眠
- 提供同步 OpenAI 兼容接口：`POST /v1/chat/completions`；Space 内部排队运行 ZeroGPU 推理
- 接口契约见主仓库 contract-v1.json（版本 1.1.1）

```bash
curl -X POST \
  "https://sunhaipeng1016-private-llm.hf.space/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-0.5b-instruct-finetuned",
    "messages": [{"role": "user", "content": "保修多久"}],
    "temperature": 0,
    "max_tokens": 32,
    "stream": false
  }'
```

响应遵循 Chat Completions 格式，判定 JSON 位于 `choices[0].message.content`。
`stream=true` 暂不支持。

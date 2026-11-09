# llama.cpp 服务 profile

`llama-server` 暴露 OpenAI 兼容 `/v1/chat/completions`，是本项目默认的模型后端。

## 启动

```bash
# Linux / macOS
bash profiles/llama-cpp/start.sh

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File profiles/llama-cpp/start.ps1
```

启动前确认 `config.env` 已配置好 `LLAMA_SERVER` 与 `MODEL_GGUF`。脚本会检查两者存在，并自动为 Windows 补 `.exe` 后缀。

## 启动参数（来自 config.env）

| 参数 | 值 | 说明 |
|---|---|---|
| `-m` | `MODEL_GGUF` | GGUF 模型文件 |
| `--alias` | `MODEL_ALIAS=cs-judge` | 对外模型名，必须与调用方 `intent.model` 一致 |
| `-c` | `CTX_SIZE=2048` | 判断层输入短，2048 足够；调小省内存/显存 |
| `-np` | `N_PARALLEL=4` | 并行槽数。判断请求极短，4 槽足够；超过约 4~8 槽吞吐趋于平坦 |
| `-ngl` | `N_GPU_LAYERS=0` | `0` 纯 CPU；`99` 全部层 offload 到 GPU（需 CUDA/Metal/Vulkan 版二进制） |
| `--jinja` | 固定 | 使用模型自带 chat template，保证 Qwen 对话格式正确 |
| `--api-key` | `API_KEY`（可空） | 仅本机监听时可留空；跨机器访问务必设置 |

> 老版本 llama.cpp 不认识 `--jinja`，启动若报 unknown argument，删掉启动脚本里这一行即可（但需确认 Qwen 的 chat template 仍被正确应用，否则判断质量会下降）。

## 两条起步路线

| | 路线 A：现成 GGUF | 路线 B：自行转换 |
|---|---|---|
| 命令 | `python scripts/download_model.py --source gguf` | `download_model.py --source hf` + `convert_to_gguf.py` |
| 需要源码 | 否 | 是（`setup_llama_cpp.py --with-source`） |
| 需要 torch | 否 | 是（`requirements-train.txt`） |
| 适用 | 快速体验、基线评测 | 微调后必须走这条 |

## 手工验证

```bash
curl http://127.0.0.1:8080/health

curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cs-judge",
    "messages": [
      {"role":"system","content":"只输出 JSON，含 need_knowledge 与 harmful 两个布尔字段"},
      {"role":"user","content":"保修多久"}
    ],
    "temperature": 0,
    "max_tokens": 32,
    "response_format": {"type":"json_schema","schema":{"type":"object","properties":{"need_knowledge":{"type":"boolean"},"harmful":{"type":"boolean"}},"required":["need_knowledge","harmful"],"additionalProperties":false}}
  }'
```

## 排错

| 现象 | 处理 |
|---|---|
| 连不上 / `Connection refused` | 确认服务已启动、`HOST`/`PORT` 一致；`curl http://127.0.0.1:8080/health` |
| 输出不是合法 JSON | 切换 `config.env` 的 `SCHEMA_STYLE`（`llamacpp` ↔ `openai`），见 `contract/README.md` |
| 判断结果明显不合理 | 确认加了 `--jinja`；小模型对 `harmful` 能力有限，用 `eval/run_eval.py` 实测，不要凭直觉 |
| 显存不足 | 换更小量化档（Q4_K_M → Q4_0）或降低 `N_GPU_LAYERS`，或 `-c` 调小 |
| 端口被占用 | 改 `config.env` 的 `PORT`，同时改 `EVAL_BASE_URL` |
| 预编译包缺 `convert_hf_to_gguf.py` | 正常，转换脚本在源码里：`setup_llama_cpp.py --with-source` |
| Win11 想用 GPU | 下载 `--backend cuda` 的资产，设 `N_GPU_LAYERS=99`；CUDA 版需要匹配的 NVIDIA 驱动 |

## 换后端

任何提供 OpenAI 兼容 `/v1/chat/completions` 的引擎都能替换（Ollama 的 `/v1`、vLLM、SGLang）。只需：

1. 改 `config.env` 的 `EVAL_BASE_URL` 与 `MODEL_ALIAS`；
2. 必要时把 `SCHEMA_STYLE` 切到 `openai`（vLLM 用嵌套 `json_schema.schema`）；
3. 重跑 `scripts/smoke_test.py` 与 `eval/run_eval.py` 对比效果。

契约 `contract/v1.json` 不需要改。

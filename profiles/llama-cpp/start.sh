#!/usr/bin/env bash
# 启动 llama-server，暴露 OpenAI 兼容 /v1/chat/completions 供判断层调用。
# 从仓库根目录运行：bash profiles/llama-cpp/start.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$ROOT/config.env"
if [[ ! -f "$CONFIG" ]]; then
  echo "缺少 config.env：cp config.env.example config.env" >&2
  exit 1
fi
set -a
# shellcheck disable=SC1090
source "$CONFIG"
set +a

: "${LLAMA_SERVER:?config.env 未配置 LLAMA_SERVER}"
: "${MODEL_GGUF:?config.env 未配置 MODEL_GGUF}"

# Windows 下预编译包里是 .exe，自动补齐
if [[ ! -f "$LLAMA_SERVER" && -f "$LLAMA_SERVER.exe" ]]; then
  LLAMA_SERVER="$LLAMA_SERVER.exe"
fi
if [[ ! -f "$LLAMA_SERVER" ]]; then
  echo "llama-server 不存在：$LLAMA_SERVER" >&2
  echo "先执行：python scripts/setup_llama_cpp.py" >&2
  exit 1
fi
if [[ ! -f "$MODEL_GGUF" ]]; then
  echo "模型文件不存在：$MODEL_GGUF" >&2
  echo "先执行：python scripts/download_model.py --source gguf" >&2
  exit 1
fi

ARGS=(
  -m "$MODEL_GGUF"
  --alias "${MODEL_ALIAS:-cs-judge}"
  --host "${HOST:-127.0.0.1}"
  --port "${PORT:-8080}"
  -c "${CTX_SIZE:-2048}"
  -np "${N_PARALLEL:-4}"
  -ngl "${N_GPU_LAYERS:-0}"
  # 使用模型自带的 chat template，保证 Qwen 的对话格式正确
  --jinja
)
if [[ -n "${API_KEY:-}" ]]; then
  ARGS+=(--api-key "$API_KEY")
fi

echo "llama-server 启动中：${ARGS[*]}"
echo "健康检查：curl http://${HOST:-127.0.0.1}:${PORT:-8080}/health"
exec "$LLAMA_SERVER" "${ARGS[@]}"

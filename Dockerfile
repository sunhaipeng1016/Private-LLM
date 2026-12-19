FROM ubuntu:22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*

# llama.cpp 官方 Linux CPU 预编译包
ARG LLAMA_TAG=b13435
RUN curl -L -o /tmp/llama.tar.gz \
    "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz" \
    && mkdir -p /opt/llama && tar -xzf /tmp/llama.tar.gz -C /opt/llama \
    && rm /tmp/llama.tar.gz

# 微调后的 GGUF（从魔搭下载，不提交进 git）
RUN curl -L -o /model.gguf \
    "https://www.modelscope.cn/models/sunhaipeng/cs-judge-0.5b/resolve/master/models/qwen2.5-0.5b-instruct-q4_k_m-finetuned.gguf"

ENV PORT=10000
EXPOSE 10000

CMD ["sh", "-c", "/opt/llama/llama-server -m /model.gguf --alias qwen2.5-0.5b-instruct-finetuned --host 0.0.0.0 --port ${PORT} -c 8192 -np 4 -ngl 0 --jinja"]

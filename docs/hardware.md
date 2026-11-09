# 硬件、量化与选型依据

## 为什么判断层选 llama.cpp 而不是 vLLM

判断层的负载画像：**0.6~1.5B 小模型 / 约 20 token 输出 / 每条消息 1 次调用 / 位于主链路关键路径（延迟敏感）/ 持续并发低**。

| 维度 | llama.cpp (`llama-server`) | vLLM |
|---|---|---|
| 形态 | 单个 C++ 二进制 | Python + PyTorch + CUDA，依赖树重 |
| 操作系统 | Win11 / Linux / macOS 原生 | 主要 Linux（Win 需 WSL2/Docker） |
| GPU | 可选，**纯 CPU 即可跑** | 必需 NVIDIA GPU（算力 7.0+） |
| 模型格式 | GGUF，Q2~Q8 / K-quant | HF safetensors；FP8 / AWQ / GPTQ |
| 显存占用 | 按需 mmap，可分层 offload | 默认预占约 90% 显存 |
| 冷启动 | 秒级 | 十秒量级（7B 参考） |
| 单流短输出延迟 | 优（量化后在消费级硬件常反超） | 相当 |
| 高并发吞吐 | slot 批处理，约 4~8 槽后趋平 | PagedAttention + 连续批处理，近线性扩展 |
| 约束解码 | GBNF / JSON Schema | xgrammar / json_schema |
| 运维可观测 | 基础 timings | Prometheus `/metrics` 原生 |
| 遥测 | 无 | 默认开匿名统计，私有部署须关 |
| 开源分发 | 一个 exe + 一个 GGUF 即可复现 | 需重建整套 Python/CUDA 环境 |

**并发拐点**是决定性的：公开实测对比普遍落在约 **4~8 个持续并发请求** —— 低于它两者相差 10~15%，llama.cpp 因运维简单胜出；高于它 vLLM 的连续批处理才拉开差距。

判断层的有效并发约等于 `QPS × 单次延迟`。输出只有约 20 token，本地小模型单次约几十毫秒，即便 20 QPS 也只有 1 个左右在途请求。业务项目里 `chat.max-concurrent-generations: 20` 是**生成侧**并发，判断请求极短，不会被压成 20 路持续并发。因此 vLLM 的看家本领在这个负载上基本用不上，却要先付 Win11 上的 WSL2/CUDA、显存预占、冷启动与遥测关闭等成本。

> 以上为选型依据，**不是本机实测**。真机数字请跑 `eval/bench.py` 后填入下方表格，别引用网上别人的 benchmark。

## 什么时候该换 vLLM

同时满足以下多条时重新评估（契约不变，只改 `base-url`）：

- 把**生成模型也本地化**（7B~14B），部署到 Linux + NVIDIA GPU 服务器；
- 真实持续并发 > 8，例如判断层同时给多个服务共用；
- 一个端点要挂多个模型 / 多个 LoRA，需要 Prometheus 指标、多卡并行；
- 那时判断模型可作为其中一个 LoRA 挂在同一实例，vLLM 的优势才兑现。

## 量化档位与内存（估算）

以 1.5B 级模型为例，**以下为估算，以实际文件大小为准**（`convert_to_gguf.py` 会打印真实体积）：

| 档位 | 权重体积约 | 适用 |
|---|---|---|
| `Q4_0` | ~0.9 GiB | 内存/显存最紧张 |
| `Q4_K_M` | ~1.0 GiB | **默认**，速度与精度平衡 |
| `Q8_0` | ~1.7 GiB | 判断质量不稳时优先试这档 |
| `F16` | ~3.0 GiB | 不量化，作精度上限参考 |

`CTX_SIZE=2048`、`N_PARALLEL=4` 的 KV cache 开销很小。纯 CPU 模式下占用的是系统内存，不需要独显。

## 平台与 GPU offload

| 平台 | 可用后端 | 说明 |
|---|---|---|
| Win11 | CPU (AVX2) / CUDA / Vulkan | 默认 `N_GPU_LAYERS=0` 纯 CPU；要 GPU 用 `setup_llama_cpp.py --backend cuda` 并设 99 |
| Linux | CPU / CUDA / ROCm / Vulkan | 同左 |
| macOS | Metal | 通常可全量 offload |

`--backend` 只影响下载的预编译包；`N_GPU_LAYERS` 可以事后单独改，不用重新下载。

## 真机基准（待填）

在本机跑：

```bash
python eval/bench.py --concurrency 1,2,4,8,16 --requests 40
python eval/run_eval.py
```

把结果填进下表，作为 README 与模型卡片的证据：

| 机器 / 后端 | 模型与量化 | `N_GPU_LAYERS` | `-np` | P50 ms | P95 ms | 吞吐 req/s | `need_knowledge` Recall |
|---|---|---|---|---|---|---|---|
| _待填_ | `_待填_` | | | | | | |

> 对比不同配置时保持量化档、并发客户端、请求集一致；否则数字不可比。

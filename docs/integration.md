# 接入业务项目（预案）

> **状态：本文档是接入预案，`AI-powered-Customer-Service` 当前未做任何改动。**
> Private-LLM 可完全独立运行、评测与微调，不依赖业务项目。

## 现状

业务项目的判断层是 `backend/.../service/IntentGuardService.java`，机制已经完整：JSON 契约、fail-open、`intent` 独立熔断、指标（`chat.intent.skipped/blocked/degraded`）、接入点（`ChatController` 的 `prepareAndStart`）。

但它当前 `intentChatModel`（`config/LlmConfig.java`）**复用 `langchain4j.provider` 的云端模型配置**，每次判断仍是一次云端调用。业务项目自己的 `技术方案.md` 也已注明「本地独立小模型是待接通的目标形态」。

也就是说：业务侧缺的只是「把判断模型指向本地端点」，判断逻辑本身一行都不用改。

## 契约对齐

两端唯一耦合是 [`contract/v1.json`](../contract/v1.json)。接入前逐项核对：

| 项 | 本仓库 | 业务侧 |
|---|---|---|
| system prompt | `contract/v1.json` 的 `system_prompt` | `IntentGuardService.CLASSIFY_PROMPT` |
| 输出 schema | `need_knowledge` / `harmful` 两个布尔 | `IntentGuardService.parse()` |
| 端点 | OpenAI 兼容 `/v1/chat/completions` | `intentChatModel` 的 `baseUrl` |
| 模型名 | `MODEL_ALIAS=cs-judge`（`--alias`） | `intent.model` |
| fail-open | `decision_policy.fail_open_decision` | `Decision.RETRIEVE` |

**system prompt 必须逐字一致**。任一端改动都要升 `contract_version` 并同步两端，否则评测口径与线上判定会漂移。

## 需要改的三处（示意，均未应用）

### 1. `application.yml` 的 `intent:` 段

```yaml
intent:
  enabled: true
  base-url: http://127.0.0.1:8080/v1
  model: cs-judge
  api-key: EMPTY          # 与 config.env 的 API_KEY 一致；留空时本地占位即可
  max-tokens: 32
  timeout-millis: 1500    # 本地小模型可显著低于云端的 3000
```

### 2. `IntentProperties.java`

新增 `baseUrl` / `model` / `apiKey` / `maxTokens` 四个字段（带默认值），把「模型配置暂时复用 langchain4j 的云端 provider」这句遗留注释删掉。

### 3. `LlmConfig.intentChatModel`

不再跟 `llm.getProvider()` 走，改成按 `intent.*` 独立装配。因为 llama.cpp / Ollama / vLLM / SGLang 都提供 OpenAI 兼容端点，一个 Bean 全覆盖：

```java
@Bean
public ChatLanguageModel intentChatModel(IntentProperties props) {
    return OpenAiChatModel.builder()
            .baseUrl(props.getBaseUrl())
            .apiKey(props.getApiKey())
            .modelName(props.getModel())
            .temperature(0.0)
            .maxTokens(props.getMaxTokens())
            .timeout(Duration.ofMillis(props.getTimeoutMillis()))
            .build();
}
```

`langchain4j-open-ai` 依赖业务项目已有，**零新增依赖**。

## 不需要改的部分

- `IntentGuardService` 的 JSON 契约、容错解析、fail-open 分支
- `ProviderHealthGuard` 的 `intent` 熔断（本地推理同样会抖会卡，熔断仍然必要）
- `ChatController` 的接入点与拒答落库逻辑
- 全部指标与告警
- 生成模型 / embedding 模型（继续走云或以后单独本地化）

## 联调步骤

1. 按 [README](../README.md) 启动 llama-server，`python scripts/smoke_test.py` 通过；
2. 业务侧改上面三处，`mvn test-compile` + `IntentGuardServiceTest`（6 条 mock 用例，不依赖真实模型，应全部通过）；
3. 端到端验证三类输入：纯寒暄 → 跳过检索；业务问题 → 正常检索；注入 → 拒答；
4. 停掉 llama-server，确认业务链路**仍然正常**（fail-open 生效，只是不再跳过寒暄）；
5. 观察 `chat.intent.degraded` 与 `circuit.state{provider="intent"}`，确认熔断与降级行为符合预期；
6. 用 `eval/run_eval.py` 的指标作为上线前的判断质量依据，不要用几条手测下结论。

## 私有与网络

- 服务默认只绑 `127.0.0.1`，`--api-key` 可选；数据全程不出本机。
- llama.cpp 无遥测。若以后换 vLLM，记得 `VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1`。
- 跨机器部署时务必设置 `API_KEY` 并走内网，不要把判断端点暴露到公网。

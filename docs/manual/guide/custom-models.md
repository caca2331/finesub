# 接入自定义模型与端点

如果你想接自己的 DeepSeek、OpenRouter、自建网关，或者微调某个出厂模型的限额与参数，只需要在 `user-data` 目录下建一份 `model_catalog.toml`（与 `config.toml` 同级）。

> 不想手写 TOML？也可以让编码 Agent 读 [模型路由与自定义端点参考](../reference/routing-and-custom-models.md) 替你生成配置，见 [让 AI Agent 替你调用与维护 FineSub](use-with-agent.md)。

## 快速接入一个 OpenAI 兼容端点

两步搞定——第一步在 `model_catalog.toml` 登记模型，第二步在 `config.toml` 绑定进预设。

### 1. 登记模型（`model_catalog.toml`）

```toml
[models.my-deepseek]
provider_tier = "deepseek"
provider_kind = "openai_compat"          # 也支持 "anthropic"
base_url = "https://api.deepseek.com"
api_model_id = "deepseek-reasoner"
max_input_tokens = 128000
max_output_tokens = 65536                # 须 ≥ 32000，低于 32000 会在转写前被拒
capability = "medium"                    # very-low / low / medium / high（用于告警提示；high 或不写时，没思考的回答不自动重问）
note = "我的 DeepSeek 接口"
```

把对应的 API Key 写进 `.env`（默认变量名是 `FINESUB_KEY_` + 大写 `provider_tier`，也可以用 `key_env` 自定义）：

```text
FINESUB_KEY_DEEPSEEK=sk-...
```

### 2. 绑定使用（`config.toml`）

```toml
[llm]
preset = "my-custom"

[llm.presets.my-custom]
name = "自定义 DeepSeek"

[llm.presets.my-custom.defaults]
media = "text"                           # 自定义端点只能纯文本

[llm.presets.my-custom.bindings]
"correction-text/quality" = "my-deepseek"
"research/quality"        = "my-deepseek"
```

> 未绑定的 `intermediate` / `efficiency` 格会自动沿用本预设的 `quality` 绑定；本预设未绑定的任务组（如上例的 `knowledge`）会回落到 `default` 预设的 Gemini（想全换就把 `"knowledge/quality"` 也绑上）。

## 三条必知限制

1. **仅支持纯文本**：自定义 `openai_compat` / `anthropic` 端点不能传音视频，须配合 `--llm-media text`（或在预设 `defaults` 里设 `media = "text"`）。
2. **非 Gemini 额度用尽行为**：除报错原文明说每日额度、或 DeepSeek 402 / OpenAI `insufficient_quota` 外，别家额度用完时多数会被按限流反复等待重试（而非当天停用）。
3. **进 `knowledge` 组先预览**：未实测模型写库前，先在一两集上跑 `finesub knowledge-update … --execute`（不加 `--apply` 只看建议、不写库），确认没问题再绑进 `knowledge` 格。

> 常用 `model_catalog.toml` 配置键速查、Anthropic / OpenAI 兼容端点联网搜索写法、接入 Decisions 弹幕浓缩服务、给打包模型打补丁、旧版 `.psv` 迁移与窗口硬门槛（`96,000 / 32,000`），见 [模型路由与自定义端点参考「`model_catalog.toml` 配置键与高级自定义」](../reference/routing-and-custom-models.md#model_catalogtoml-配置键与高级自定义)。底层适配器契约见 [docs/provider-adapters.md](../../provider-adapters.md)。

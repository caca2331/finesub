# 模型路由与代理

这页解决三个常见需求：**换预设 / 挑指定模型、挑难度档（质量 vs 速度）、配置网络代理。**
如果你想接入第三方自定义端点（如 DeepSeek、OpenRouter），请看下一页 [接入自定义模型与端点](custom-models.md)。

## 常用配方（直接抄进 `config.toml`）

`config.toml` 位于 `%LOCALAPPDATA%\FineSub\user-data\config.toml`（没有就新建；源码运行在仓库根）。

- **只用 Antigravity（agy）订阅，不配 API Key**：
  ```toml
  [llm]
  preset = "agy"
  ```
- **先花免费 Gemini Key，用完自动接 agy 订阅**：
  ```toml
  [llm]
  preset = "agy-hybrid"
  ```
- **给所有远程 API 配 HTTP 代理**（Clash / v2rayN）：
  ```toml
  [api]
  proxy = "http://127.0.0.1:7890"
  ```
- **临时这次换一个预设或单个模型（不改配置文件）**：
  ```powershell
  # 超长视频快速粗纠一遍找亮点
  finesub long.mp4 --stage final-srt --llm-preset agy-fast

  # 仅本次指定某个模型（纯文本模型要加 --llm-media text）
  finesub input.mp4 --stage final-srt --llm-model local-codex-gpt-6_2-sol --llm-media text

  # 只换准备任务那一步的模型（可重复传多个任务组）
  finesub input.mp4 --stage final-srt --llm-model research=local-claude-sonnet
  ```
- **不想写整套预设，只定一个全局优先模型**：
  ```toml
  [llm.preferred_targets]
  default = "local-codex-gpt-6_2-sol"
  ```

> `--llm-model` 和 `[llm.preferred_targets]` 都是整体换绑、不保留原回退链。出厂模型名清单、自定义模型组与多层覆盖顺序见 [模型路由与自定义端点参考](../reference/routing-and-custom-models.md)。

## 出厂五个预设怎么选

| 预设名 | 适用场景 | 默认行为 |
| --- | --- | --- |
| `default`（默认） | 配了 Gemini API Key | 纯 API，优先免费档，支持听音频 |
| `agy-hybrid` | 既有 Gemini 免费 Key 又有 agy 订阅 | 先耗免费 API，用完切 agy（纯文本优先 agy Sonnet 5.5，带音视频自动落到 agy Gemini Helium / 4 Hydrogen / 4 Neon）；检索按 `--llm-retrieval` 过滤 |
| `agy` | 只想用 agy 订阅，零 API 配置 | 纯订阅（文字优先 Sonnet 5.5、音视频走 agy Gemini），**默认 `retrieval = "native"`**（用 agy 自带的搜索，要查出处可改 `--llm-retrieval local`） |
| `fast` / `agy-fast` | 两三小时录像快速粗纠找切片亮点 | 便宜档、纯文本、不联网、4 窗并行，速度极快 |

> `fast` / `agy-fast` 是长素材粗纠预设，与短素材单窗的 `--llm-fast` 快速模式是两回事。

## 核心开关一览

这些开关既可以写在命令行上，也可以写进自定义预设的 `[llm.presets.<名>.defaults]`：

| 开关 | 可选值 | 默认 | 说明 |
| --- | --- | --- | --- |
| `--llm-difficulty` | `quality` / `intermediate` / `efficiency` | `intermediate` | **定位档位**：`intermediate` 适合多数素材；多人对谈、陪看旁轨或追求最高质量用 `quality`（默认开启说话人裁判与校对，更费额度）；额度紧张用 `efficiency`（换 lite 模型、仅出厂默认风格） |
| `--llm-media` | `text` / `audio` / `video` | `audio` | `audio` 让模型边听边纠；`video` 再给画面（名牌/对话框，约多花 55% 媒体 token）；纯文本模型必须选 `text`。另给独立视频源用 `--llm-video <视频>`（模型仍听输入音频） |
| `--llm-retrieval` | `none` / `local` / `native` | `local` | `local` 按 **Exa → Parallel → Nimble → Tavily → Gemma 4（免费 Key）** 检索后喂给模型（前四家[不填 Key 也能用](env.md#联网搜索不填-key-也能用)）；`native` 用模型自带联网搜索（免费 Gemini 里只有 2.5 Flash 能搜，但它能力档偏低、接不了纠错，见 [模型一览](models.md)）；`none` 不联网 |
| `--llm-continuity` | `serial` / `parallel` | `serial` | `serial` 逐窗串联上下文更连贯；`parallel` 多窗并发提速（配 `--llm-parallel-windows`） |
| `--knowledge` | `none` / `read` / `update` | `read` | 知识库读写模式，见 [知识库与翻译风格](knowledge.md) |

纯文本模型（含所有自定义端点）要在预设的 `defaults` 里写 `media = "text"`：默认是 `audio`，不改的话它们会被回落、跳过或报错。

## 网络代理：`[api] proxy`

所有远程 API 请求（Gemini、OpenAI/Anthropic 兼容端点、联网搜索、以及全部云端转写后端）共用这一条代理配置（旧写法 `[llm] proxy` 仍兼容读取，两者同写以 `[api]` 为准）：

```toml
[api]
proxy = "http://127.0.0.1:7890"   # 仅支持 HTTP 代理，不支持 socks5://
```

- 不写时自动沿用系统 `HTTPS_PROXY` / `HTTP_PROXY`；写 `proxy = "<url>"` 或 `proxy = "direct"`（强制直连）则忽略系统环境变量，且运行中途改完下一条请求即生效。
- 模型/软件下载走独立镜像设置，本机 Agent CLI（agy / Codex / Claude Code）走各自的代理配置。

> **代理出口提醒**：Gemini 会对部分机房或高风险共享 IP 拒答。如果出现「搜索正常但纠错频繁失败」，换一个代理节点往往就能解决。

> 完整的出厂模型 ID、进度作废条件、4 层路由与 `execution_policy`、切 `efficiency` 续跑边界、`thinking` 档位与挑弹幕任务组，见 [模型路由与自定义端点参考](../reference/routing-and-custom-models.md)。底层契约见开发者文档 [docs/llm_harness_routing.md](../../llm_harness_routing.md)。

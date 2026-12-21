# 环境变量与 API Key 详解

所有 API Key 统一写在 **`.env`** 文件里：
- **安装版**：`%LOCALAPPDATA%\FineSub\user-data\.env`
- **源码运行**：仓库根目录 `.env`（切勿提交到 git；也可用 `FINESUB_ENV_FILE` 指定路径）

写好后跑 `finesub keys` 确认能读到（默认打码显示，加 `--reveal` 看明文；系统环境变量里的同名变量会覆盖 `.env`）。源码运行没有独立的 `finesub keys`（若 PATH 上同时装了安装版，该命令读的是安装版的 `.env`），直接跑一次任务确认即可。用 Windows 记事本新建时，「保存类型」务必选「所有文件」，防止存成 `.env.txt`。

## 账户级加密保护（Windows）

在 Windows 上，你写进 `.env` 的明文 Key 会在下次运行 FineSub 时**自动加密并绑定当前 Windows 账户**（防止误传文件泄露）：

- **不要删文件首行的 `FINESUB_KEYRING`**，删掉后所有密文 Key 都无法解密。
- **换电脑、重装系统或换 Windows 账户前**，先导出明文备份：
  ```powershell
  finesub keys --out backup.env
  ```
- **拷到别的机器或账户**：解不开的 Key 会被视为「未配置」并打告警（原 `.env` 不会被改动）；把解不开的值**全部**重填明文，下次运行即按新账户重新加密。
- 随时可以直接往 `.env` 追加明文 Key，下次运行自动加密；Linux / macOS 仅做基础混淆，拷贝到其他机器仍可直接读取。

## 多 Key 池化与服务开关（`config.toml`）

`.env` 里一家服务可以放多把带名字的 Key，构成一个 Key 池；在 `config.toml` 里用 `[providers]` 开关整家服务，用 `[pools]` 筛选、去重和重排启用顺序：

```toml
[providers]
gemini_free = true
gemini_paid = true
exa = true
gemma4_grounded = true
tavily = true

[pools]
gemini_free = ["main", "spare"]
```

> 省略或写空列表 `[]` 会按默认数量启用（停用整家服务须在 `[providers]` 设为 `false`），完整默认数量与告警规则见 [Key 池规则、环境变量与额度冻结](../reference/agent-and-runtime.md#key-池规则环境变量与额度冻结)。

## 各家 Key 申请与配置

### Gemini（Google AI Studio）

打开 [Google AI Studio](https://aistudio.google.com/apikey) 创建 Key，写入 `.env`：

```text
GEMINI_FREE={"main":"AIza...","spare":"AIza..."}
GEMINI_PAID={}
```

- **额度按 Google Cloud 项目算，不按 Key 算**：同一个项目里建多把 Key 不会增加免费额度，需要多份额度请在不同项目里建 Key。免费额度每天太平洋时间零点刷新（北京时间夏令时 15:00、冬令时 16:00）。
- **大概够跑多久**：单项目免费额度一天约够纠 **3–4 小时**素材（默认 `intermediate` 档；`quality` 档约 2 小时，不含知识更新；用完当天自动停下，第二天原样重跑接着做）。

### 免搜索 Key 的中文定名核查

源码安装可选用 [WebRouter](../reference/agent-and-runtime.md#webrouter)。开启前请确认允许把查询词发给外部服务。

### Exa（推荐的免费联网搜索）

在 [Exa Dashboard](https://dashboard.exa.ai/api-keys) 注册即可，免费档不用绑卡：每月 1 日余额重置为 10 美元（用不完不累积），在控制台做完新手引导再送一次 10 美元。FineSub 用 Exa 的深度搜索并附摘要，每次约 0.02 美元，10 美元约够 450 次（按 2026-12 的官方价格）。余额用完后 Exa 拒绝请求、不会扣费，FineSub 自动换下一把 Key 或下一家搜索服务：

```text
EXA_KEYS={"exa1":"exa-..."}
```

### Tavily（搜索备用回退）

本地联网检索（`--llm-retrieval local`，默认）按 **Exa → Gemma 4 联网检索（复用 `GEMINI_FREE`）→ Tavily** 依次回退，未配则跳过：

```text
TAVILY_KEYS={"t1":"tvly-..."}
```

### 云端转写服务 Key

云端转写（MAI2 / Qwen-Audio / ElevenLabs Scribe / MOSS Pro / Gemini Transcribe 1）的申请步骤与变量名，见 [转写后端选择「各家 Key 怎么配」](asr-backends.md#各家-key-怎么配含防扣费提醒)。

## 额度冷却与手动解冻（`finesub quota`）

某把 Key 或本机 Agent 额度耗尽/被拒后会被暂时搁置，避免反复白撞限流；如果你已经充值、换档或确认额度已恢复，可以提前解冻：

```powershell
finesub quota                               # 查看当前被搁置的 Key 与当日用量
finesub quota thaw elevenlabs/scribe_v3/main  # 按列表完整名字放回
finesub quota thaw agent                    # 也可按前缀放回（elevenlabs、moss-pro、GEMINI_FREE、agent、search）
finesub quota thaw --all                    # 全部放回
```

> 各服务的精确冷却时长、`tokcount` 与 `GEMINI_BASE_URL` 边界见 [Key 池规则、环境变量与额度冻结](../reference/agent-and-runtime.md#key-池规则环境变量与额度冻结)。

## 最小可用组合

- **只跑本机 ASR → raw SRT**：无需任何 API Key（源码单独跑 LLM dry-run 且本地 `tokcount` 在位时也可不配 Key）。
- **只用免费额度出中文字幕**：只配 `GEMINI_FREE`（1 把 Key 即可同时用于纠错和 Gemma 4 联网搜索），建议顺手补上免费的 `EXA_KEYS` 提升专名准确率。只配 `GEMINI_PAID` 时无法用 Gemma 4 搜索，需配 `EXA_KEYS` 或 `TAVILY_KEYS` 才会有本地检索。
- **已有 Antigravity 订阅**：`.env` 可以完全不建，只在 `config.toml` 写 `[llm]` + `preset = "agy"`。

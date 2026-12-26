# 2. 接入 AI 纠错翻译

FineSub 的本地语音识别可以离线生成原文字幕；要进一步**修正听错的人名和专有名词、并翻译成中文**，需要配一个 AI 后端。这里先配最通用的免费 Gemini API Key。

## 先确认能访问 Google（中国大陆用户必看）

中国大陆网络无法直连 Google AI Studio 和 Gemini 接口。**必须先自备并开启可访问 Google 的代理软件**（如 Clash、v2rayN 等），确认浏览器能打开 Google 后，在软件设置里找到它的 **HTTP 代理端口**（常见为 `7890` 或 `10808`，以你的软件界面显示为准），写进 FineSub 配置文件：

1. 打开 Windows 文件资源管理器，在顶部地址栏粘贴 `%LOCALAPPDATA%\FineSub` 并回车（如果提示找不到，先在地址栏打开 `%LOCALAPPDATA%`，新建一个名为 `FineSub` 的文件夹）。
2. 进入 `FineSub` 文件夹，新建一个名为 `user-data` 的子文件夹并打开（完整路径即 `%LOCALAPPDATA%\FineSub\user-data`）。
3. 在 `user-data` 里新建纯文本文件 `config.toml`，写入下面两行（把 `7890` 换成你的实际 HTTP 端口）：

```toml
[api]
proxy = "http://127.0.0.1:7890"
```

> **Windows 记事本避坑**：保存时「保存类型」务必选**「所有文件」**，文件名精确为 `config.toml`，不要被悄悄存成 `config.toml.txt`。海外或可直连 Google 的网络请直接跳过这一步。

## 申请一把免费 Gemini API Key

Google AI Studio 提供每日免费额度（具体上限以 Google 当期政策为准，日常单项目免费额度大约可纠几小时素材；用完当天会停下，次日原样重跑即可接着做）。

1. 打开 [Google AI Studio](https://aistudio.google.com/apikey) 登录 Google 账号，点 **Create API key** 生成一把密钥（`AIza` 开头）。
2. 打开上面同一个文件夹：在资源管理器顶部地址栏粘贴 `%LOCALAPPDATA%\FineSub\user-data` 并回车（如果前面跳过代理步骤、目录还不存在，先按上面的方法在 `%LOCALAPPDATA%` 下新建 `FineSub`，再在里面新建 `user-data`）。
3. 在 `user-data` 里新建纯文本文件，命名为 `.env`（记事本「保存类型」同样选**「所有文件」**，防止存成 `.env.txt`），写入下面这一行（把 `AIza你的密钥` 换成刚复制的密钥，保留花括号和英文双引号）：

```text
GEMINI_FREE={"main":"AIza你的密钥"}
```

4. 保存后，在 PowerShell 里跑一次检查：

```powershell
finesub keys
```

能看到打码后的 `GEMINI_FREE   main=AIza...` 这一行，就说明 `.env` 已被正确读到（这一步只验证本地文件格式，不会联网测试代理；网络是否通畅会在下一步试跑时确认）。

> 其他情况：已有本机 Antigravity / Codex / Claude Code 等订阅想免 Key 运行，见 [用本机 AI 订阅跑](../guide/agent.md)；配置多把 Key、联网搜索（不填 Key 也能用）或了解 `.env` 加密保护见 [环境变量与 API Key 详解](../guide/env.md)；接入其他模型或自定义端点见 [接入自定义模型与端点](../guide/custom-models.md)。

下一步：[跑出第一份中文字幕 →](first-subtitle.md)

# 自建共享知识库

如果你想给字幕组或同好圈子开一个共享知识库，让成员拉取统一词表、投稿新术语，这篇教你搭起来。只用别人的共享库看 [知识库与翻译风格](knowledge.md#和别人共用一个知识库) 就够了。

> **先明确一件事：审核必须人工把关。** 投稿内容可能夹带错误或恶意指令，FineSub 故意不支持「无人值守自动通过」。开库前请确认你愿意定期花几分钟审核投稿。

开库需要一份源码仓库（审核时要在本地起服务，详见 [从源码安装](source-install.md)）。下面命令以安装版 `finesub knowledge-share` 为例，源码运行换成 `python -m finesub.llm.knowledge.share`，注意**不要混用两套入口**，免得读到不同的 `config.toml`。下文只写最常用的选项，其余（如 `relay --limit` / `--purge-days`、`review --lease-seconds`、`conflicts --resolve` / `--dismiss`）用 `finesub knowledge-share <子命令> --help` 查。

## 两种部署方式怎么选

| 对比项 | Cloudflare 信箱形态（推荐） | 整台 VPS 服务端 |
| --- | --- | --- |
| 公网组件 | 一个 Cloudflare Worker（仅中转投稿与快照） | 完整后端服务 |
| 服务器费用 | 免费档基本够用 | 需自备常开 VPS |
| API Key 安全性 | 审核全在本机跑，Key 从不上公网 | 需放服务器 |
| 日常维护 | 定期跑一条 `relay` 收发 | 无需收发，但需维护机器在线 |

两种方式对**投稿者和拉取者完全透明**，命令一模一样。

## 搭起 Cloudflare 信箱（推荐）

需要一个免费的 Cloudflare 账号和 Node.js：

```powershell
cd deploy/share-worker
npx wrangler login
```

1. **生成维护者口令**（先建好 `D:\share-keys` 目录；写进单行 UTF-8 无 BOM 文件，别用 PowerShell `>` 重定向）：

```powershell
python -c "import secrets, pathlib; t = secrets.token_urlsafe(32); pathlib.Path(r'D:\share-keys\mailbox.token').write_text(t, encoding='utf-8'); print(t)"
```

2. **上传口令并部署 Worker**：

```powershell
npx wrangler secret put MAINTAINER_TOKEN
npx wrangler deploy
```

> `MAINTAINER_TOKEN` 写进 Cloudflare 后无法读回，本机文件是唯一副本；若丢失，重新生成并上传覆盖即可，不影响已有队列与库内容。部署完成后会得到 `https://<worker名>.<子域>.workers.dev`（首次选定的子域基本不可更改，部署后约几十秒全球生效）。

## 生成签名密钥（必须做）

快照必须由你的私钥签名，成员拉取时才防篡改：

```powershell
finesub knowledge-share keygen --out D:\share-keys\signing.key
```

- **私钥（`signing.key`）**：只留在本机并自行备份，绝不上传。若遗失需重新生成：配置里写死 `signing_key` 的成员须改填新公钥，未写死、靠首次拉取记住钥匙的成员拉取时加一次 `--accept-new-key`。
- **公钥（命令打印出的那一行）**：发给成员写进 `config.toml` 的 `[share]`；不写也能用，客户端会在首次拉取带签名快照时自动记住这把钥匙，之后只认它：

```toml
[share]
remote = "https://<你的 Worker 地址>"
signing_key = "<你的公钥>"
```

> 整台 VPS 服务端启动时加 `--signing-key-file` 也能签名，防口令泄露（但私钥放在那台机器上，防不住机器本身被攻破）。

## 日常三步审核循环

你本机 `--server-root` 下的 `share-server.sqlite` 是唯一真相库。第 2 步起本机临时审核服务前，先照上面同样方式另生成一份本机口令 `D:\share-keys\local.token`（与信箱口令 `mailbox.token` 无关，起服务和本机 `review` 共用这一份）：

```powershell
# 1. 收取信箱里的投稿，并推送最新签名快照
finesub knowledge-share relay --remote https://<你的 Worker 地址> `
  --server-root D:\share-data `
  --mailbox-token-file D:\share-keys\mailbox.token `
  --signing-key-file D:\share-keys\signing.key

# 2. 在本机起临时审核服务（另开终端），逐项审核
python -m finesub.llm.knowledge.share.server --root D:\share-data --port 8787 `
  --maintainer-token-file D:\share-keys\local.token
finesub knowledge-share review --remote http://127.0.0.1:8787 `
  --maintainer-token-file D:\share-keys\local.token

# 3. 审核完成后再 relay 一次，把新快照发布出去
finesub knowledge-share relay --remote https://<你的 Worker 地址> `
  --server-root D:\share-data `
  --mailbox-token-file D:\share-keys\mailbox.token `
  --signing-key-file D:\share-keys\signing.key
```

> - **`relay` 选项**：不写 `--remote`（也没在 `config.toml` 配 `[share] remote`）就会连内置信箱，所以要写上自己的 Worker 地址；不带 `--signing-key-file` 会直接报错退出，只想收投稿、暂不发快照时加 `--no-publish`。
> - **`review` 选项**：默认只列出待审清单；加 `--execute` 才调用 AI 辅助核查；加 `--post --queue-id <ID>` 提交裁定前会展示出处链接等你确认 `y`（已确认过可加 `--yes` 跳过交互，证据门槛未满但人工确认可放行时加 `--override-thresholds "理由"`）。

## 备份、搬家与成员接入

- **备份与搬家**：备份只需拷贝 `share-server.sqlite`，但务必在**服务停下时拷贝**或使用 `sqlite3` 的 `.backup` 命令保证一致性（切勿从公开快照重建，否则库身份改变会被所有客户端拒收）。换域名或迁移到 VPS 后，**不要靠 HTTP 重定向引流**（客户端遇到重定向会报错而不是跟随），直接发新地址并通知成员首次拉取时加一次 `--accept-move`。
- **成员接入**（必须使用 `https://`，本地测试除外）：
  ```powershell
  finesub knowledge-share register --remote https://<你的地址>
  finesub knowledge-share pull --remote https://<你的地址>
  ```
- **防滥用限额**：匿名注册每天限 20 个（信箱同 IP 每天 3 个）、总量 500 个，注册满 7 天仍无待审或已批准投稿的凭据会被收回；每人最多 5 份待审、全局最多 200 份待审，30 天未审自动过期。

> 整台 VPS 服务端的部署指南见 [`deploy/share-server/README.md`](../../../deploy/share-server/README.md)（日常审核同样用 `review --remote <VPS 地址>`），Worker 协议与配额常量见 [`deploy/share-worker/README.md`](../../../deploy/share-worker/README.md)。

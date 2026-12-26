# 重跑清理与批量控制面

本页涵盖三类精确操作规范：**按产物依赖链精准删文件重跑**、**重试用尽之后怎么继续**，以及**批量流水线的 `tasks.jsonl`、`queue.jsonl` / `control.jsonl` 与 `--resume-batch` 契约**。常规产物用途与 CSV 抽查见 [运行产物与阶段控制](../guide/outputs.md)；批量入门见 [批量处理](../guide/batch.md)。

## 重跑与产物清理规则

FineSub **只按文件存不存在决定是否跳过阶段**，改了参数直接重跑不会重新算已经做完的步骤。要重跑哪一步，必须把这一步和它下游的全部产物一起删掉再重跑。

### 认回原任务目录与另开一份

- **认回原任务目录**：安装版单个输入靠**同一个输入路径**认回原目录，且**输入路径必须写在所有选项参数前面**（例如 `finesub input.mp4 --stage final-srt --llm-model ...`），终端开头打印 `Continuing task ...` 即说明命中原目录；如果上次传了 `-o`，重跑传同一个 `-o`。
- **要出中文字幕别漏 `--stage final-srt`**：不写默认停在 `raw-srt`；换纯文本 LLM 模型时记得同时加 `--llm-media text`（见 [模型路由](../guide/model-routing.md#核心开关一览)）。
- **留着原结果、另试一组参数**：源码运行换一个 `--name <新名字>`，批量模式在 manifest 行里换一个 `"name"`；安装版单个输入同一源会归入同一任务（单换 `--name` 不另开），请加 `-o <新的 SRT 路径>`（如 `-o D:\字幕\试跑\input.srt`）。

### 产物上下游依赖链

「及之后全部」按以下从上游到下游的顺序数：

```text
-vocal.ogg → -vad.json / -vad-energy.npz → -aligned.json → -stable.json → -diar-rows.json
→ -raw.srt → -speaker-judge.json → -translated.srt / -corrected.srt / -annotated.csv / -pass2-* / .llm-artifacts/ → 成品 .srt
```

不在这条线上的：`-diar.json` 与 `-diar-evidence.npz` 只在重做人声分离或说话人分离时删；`-metadata.json` 不用管；**`<名字>-cloud/` 别删**（保留云端付费转写缓存）。

### 完整重跑清理表

| 想重跑什么 | 需要删掉的文件 |
| --- | --- |
| 人声分离（开关 `--separate` 等） | `-vocal.ogg` 及之后全部（以及 `-diar.json` / `-diar-evidence.npz`） |
| 切换转写后端（换 `--asr`） | `-aligned.json`、`-stable.json` 及之后全部（**保留 `<名字>-cloud/`**，切回或给组合模式仍可复用） |
| 语音检测 / 识别 / 分句（换 `--model`、`--split-length-scale`） | `-vad.json`、`-vad-energy.npz`、`-aligned.json` 及之后全部（留着 `-vocal.ogg` 免重分离） |
| 只重做稳定化（换 `--asr-stabilize-profile`） | `-stable.json` 及之后全部（留着 `-vad*` 与 `-aligned.json`） |
| 只重做说话人分离 | `-diar.json`、`-diar-evidence.npz`、`-diar-rows.json`、`-raw.srt`、`-speaker-judge.json` 及 LLM 产物 |
| 只重做说话人裁判 | **只删 `-speaker-judge.json`**，再带 `--diarize judge-text`（或 `judge-audio`）原样重跑——纠错不重跑，只改写 `-annotated.csv` 的 `spk` 列与分轨导出（例外：[一步纠错兼认人](asr-and-diarization.md#一步纠错兼认人)的任务须连纠错一起重做：删成品 `.srt`、`-translated.srt`、`.llm-artifacts/` 与旧 `-speaker-judge.json`；未出成品时也可只加 `--no-resume`）。一体转写任务的裁判合过或拆过行时（`-speaker-judge.json` 里有非空的 `line_merges` 或 `cue_splits`：新判的单元总带这两个字段，没合拆就是空表），只删它重判不会再合拆，分轨按没合拆的行重建，与已写的成品对不上（不会提示）；要两边一致，连成品 `.srt` 与 `-translated.srt` 一起删再原样重跑（纠错按新判的行重做，输入没变的窗照旧复用；只加 `--no-resume` 不行，成品在就不重跑纠错） |
| 只重做 LLM 纠错翻译 | `-translated.srt`、`-corrected.srt`、`-annotated.csv`、`-pass2-*`、`input.srt` 及 `.llm-artifacts/`（留着 `-speaker-judge.json` 可免重判说话人，但若从 `quality` 档改用 `intermediate` 档加裁判会拒跑，详见 [一步纠错兼认人](asr-and-diarization.md#一步纠错兼认人)；未出成品时也可只加 `--no-resume` 强制重跑窗口） |
| 只重做最后的后处理（换 `--postprocess-profile`） | 只删成品 `input.srt`（留着 `-translated.srt`，不花任何 API 额度） |
| 只重做字幕时间轴（改 `[postprocess]` 停留时间） | 原文导出删 `-raw.srt`；翻译成品只删成品 `input.srt`（不重跑 LLM） |

### 导出边界与行号对齐注意

- **片尾尾部提示**：如果识别输出的最后几行起始时间已经晚于音频结尾，后处理会把它们压成约 1 毫秒排在片尾并打印一条 `Warning:`（带文件名与条号）。文字仍在 SRT 里，只是播放时一闪而过，需要保留时手动并进前一条即可。
- **CSV 与成品 SRT 错行边界**：`-annotated.csv` 的行与 `-corrected.srt` 一一对应；但**中文只纠错任务里的纯垫词行**（`translation` 列为空）以及**旁轨选择隐藏的 `media` 行**不写入成品 `.srt`。给成品分轨或核对时，先从 CSV 第 N 行对到 `-corrected.srt` 第 N 条，再按时间到成品里找（或过滤掉空 `translation` 与已隐藏的 `media` 行后再按序对齐）。

## 重试用尽之后

有些失败不是网络或额度的问题，而是模型对某一小段反复给不出能用的回答；联网搜索没搜成也按这里的办法处理。任务会先自动重试，仍不行就停下，报错写明是哪一段；**已经做完的部分都留着**，接下来有这几条路：

- **再跑一次**：原命令原样重跑，只对还坏着的那一段重新问一次，别的不重做、不重复花额度。
- **带着问题继续**：原命令加上 `--accept-flawed` 再跑。那一段保留现有的结果，不再重试，打一条 `Warning:` 写明位置，任务往下走。
- **换一家转写那一段**（只管下表第一种情形）：原命令加上 `--asr-fallback gemini-transcribe`（或 `mai2` / `scribe`）再跑。只把那一段的音频发给这一家，别的段不动；要有它的 Key，按它的价钱与额度算（见 [转写后端选择](../guide/asr-backends.md)）。

不想守着的，一开始就带上 `--accept-flawed`（或在 `config.toml` 写 `[run]` 的 `accept_flawed = true`，批量清单里逐行写 `"accept_flawed": true`）：重试照做，用尽了自动继续。配置里开着、这一次想停下来看，写 `--no-accept-flawed`。

- **适合开着**：只想拿到一份能看的字幕。平时结果和不开一样；偶尔有一小段过不了，也能拿到其余部分。
- **适合不开**：看重每一段的质量，或者让 Agent 代跑。停下时按报错和下表处理：再跑一次、换一家转写、换模型，或确认无妨再放行。

`--asr-fallback` 同样可以一开始就带上，或写进 `config.toml`（`[asr]` 的 `fallback = "gemini-transcribe"`）。它与 `--accept-flawed` 一起给时先换一家，那一家也没写出文字才照收原来的。两家都写成同一类别的语言时，当作那里本来就在说那种语言，用原来的文字、不算带着问题。替补那一家没配 Key、额度用尽或断网，任务照样停下。

| 会遇到的情形 | 自动重试怎么做 | 放行之后留下什么 |
| --- | --- | --- |
| `moss-pro` / `qwen-asr` 把某一段写成了别的语言（只在传了 `--language` 时检查） | 2 分钟以上的段切成两半各问一次，更短的原样再问一次 | 模型原来写的那段文字。报错里引了开头几十个字：如果那里本来就在说（或唱）另一种语言，它就是对的 |
| 某个 LLM 纠错窗口的回答总过不了校验，或被模型的内容过滤拦死 | [两档重试与对半拆窗](cli-options.md#分块上限覆盖与窗口失败边界) | 过了校验的行照用；其余的行直接用识别出来的原文（没有纠错、没有翻译），在 `-annotated.csv` 的 `note` 列写着「未纠错」 |
| 准备任务（查资料、写素材背景）一直给不出能用的回答 | 格式不对就重问，最多 6 次 | 各窗没有素材背景，只有你在 `--extra-info` 里写的说明，纠错质量会差一些；很长的素材分块准备时，只有失败的那一块没有 |
| 自动选风格（`--style auto`）一直没选出来 | 同上 | 按没有选风格处理 |
| 本地联网搜索（`--llm-retrieval local`）在准备任务或某个窗口里有没搜成的（一条就算）：断网、限流、几家额度都用完 | 每条查询依次问[几家搜索服务](../guide/env.md#联网搜索不填-key-也能用) | 照常纠错翻译，只是缺了没搜成的结果，专名可能不准，**这部分不写进知识库**：窗口有没搜成的就不写这一窗；准备任务有没搜成的，整个任务都不写（很长的素材分块准备时，只是那一块对应的窗口不写） |

- **想把放行过的地方补回来**：转写的那一段，按上面的清理表重做；LLM 的窗口与准备任务，删掉成品 `.srt` 与 `-translated.srt`，不带 `--accept-flawed` 再跑一次（配置里开着就写 `--no-accept-flawed`），只重问当时没过的窗口、重做没搜成的准备任务（已经纠错完的窗口不跟着重做，也仍然不写进知识库）。放行了哪些，任务报告的「Accepted With Flaws」一节逐条列着。
- **大半窗口都不行时仍会停**：一次运行里放行的窗口到了 3 个、又超过这次做完的一半，多半是模型或设置不对，继续只会得到一份没翻译的字幕。被内容过滤拦死的窗口不算在内（那多半是素材本身的原因）；要是整份素材都被拦，任务会跑完，但字幕全是原文，看 `Warning:` 能看出来，换个模型再跑。换好模型之后，先不带 `--accept-flawed` 跑一次，放行过的窗口才会重新问。
- **不归它管的**：除了上表的联网搜索，断网、额度用尽、没配 Key 带不带都会停下，处理好原因后原命令重跑即可。

## 批量清单、控制面与断点续批

批量模式下，下载（×2，`--download-workers`）、本地语音识别（×1，独占显卡，队列深度 `--asr-queue-size`）、LLM 纠错（×2，`--max-parallel-tasks`）三段流水线重叠推进；云端转写（`--asr` 非本地）另开 2 路并发，不排在本地显卡队列后。自定义批次目录名用 `--batch-id <名称>`。

### `tasks.jsonl` 契约与冲突规则

- **编码与路径**：每行一个完整 JSON 对象，**UTF-8 无 BOM**，`source` 必填。Windows 路径建议统一用正斜杠 `D:/目录/文件.mp4`（反斜杠必须双写 `\\`）。
- **逐项覆盖参数**：**逐项管线选项**均可写进行里，去掉 `--`、横杠改下划线（例如 `--llm-difficulty quality` → `"llm_difficulty": "quality"`，`--no-separate` → `"separate": false`）。命令行参数作整批默认，行内写法优先。
- **只能放命令行、禁放 manifest 的运行器级参数**（写进 manifest 会因未知键报错）：`--batch-id`、`--resume-batch`、`--llm-preset`、`--download-workers`、`--asr-queue-size`、`--max-parallel-tasks`、`--retry-failed` 等。
- **只能放 manifest 行内、禁放批量命令行的逐素材选项**：`-o/--output`、`--name`、`--task-id`、`--task-artifact-dir`、`--llm-video`、`--side-track`、`--refined-srt`、`--asr-transcript`。
- **三个批量专用键**：`source`（本地路径或 URL，必填）、`priority`（数字越大越先跑，默认 `0`）、`group`（同 `group` 名在 LLM 阶段严格按顺序一次跑一个）。
- **同批与跨批冲突**：
  - **同一批内**列两次同一个源、不同目录同名文件，或两行共写同一个 `output` / `task_artifact_dir` 会被直接拒绝；不同写法指向同一视频的 URL 在下载解析出视频 ID 时拦截，**仅使该项失败**、不影响批内其他任务。
  - **跨批同名**：产物默认落在当前目录 `out/<输入名>/`，不同批次有同名文件须在 manifest 里给不同 `"name"`，否则后一批会直接复用前一批成品。

### `queue.jsonl` 与 `control.jsonl` 实时控队

启动后在 `out/batch/<批次 ID>/` 下生成：

- **`queue.jsonl`（只读）**：运行器实时更新队列现状，查 `_state`（`queued` / `running` / `done` / `failed` / `skipped` / `dropped`）与在跑项的 `_stage`（`download` / `asr` / `llm`）。
- **`control.jsonl`（只追加）**：每行一条 JSON 指令，几秒内生效：
  - 追加新任务：`{"source":"D:/media/new.mp4","language":"ja"}`
  - 插队：`{"item":"new.mp4","priority":10}`（`item` 填 `queue.jsonl` 里的任务名）
  - 撤回：`{"item":"ep03.mp4","drop":true}`（只撤回当前无阶段在跑的项，含两阶段间的 `queued`；已在跑的不打断；**永久操作**，记为 `_state: dropped`，后续 `--resume-batch` 不再拾起）
- **Windows PowerShell 5.1 中文避坑**：含中文路径不要用 `Add-Content`（默认写 GBK 或带 BOM），改用：
  ```powershell
  [IO.File]::AppendAllText("$PWD\out\batch\20261212-101500\control.jsonl", '{"source":"D:/直播/新录像.mp4"}' + "`n")
  ```
- **追加原 `tasks.jsonl` 的边界**：首次 `--manifest` 运行期间往原 `tasks.jsonl` 末尾追加带换行的完整行会自动拾取（只追加不修改，已消费行改动不重跑；进程退出后再追加归下次运行）。**但 `--resume-batch` 续批运行期间不再读原 `tasks.jsonl` 追加的行**，此时加任务只能走 `control.jsonl`（或停机后写在 `finesub --resume-batch <批次 ID>` 后面）。

### 失败、中断与 `--resume-batch` 精确规则

- **重试与退出码**：单项失败按**阶段**自动重试一次（`--retry-failed N` 可调，`0` 关闭；不重跑已完成先序阶段；转写写错语言、LLM 大半窗口都不行这两种除外：前者已经重试过，后者马上重跑也没用，见[重试用尽之后](#重试用尽之后)）。最终若有失败或未完成项（含中断跳过的项；`dropped` 不算），整批以**退出码 `1`** 结束。
- **中断与原子落盘**：按一次 `Ctrl+C` 等当前步骤收尾后退出，连按两次立刻退出。各阶段产物（`-vocal.ogg`、`-aligned.json`、`-stable.json`、`-raw.srt`）与 `queue.jsonl` 均先写临时文件再原子替换，意外断电后直接 `finesub --resume-batch` 即可接续（旧进程锁随重启失效）。
- **续批参数覆盖与优先级**：
  - **已完成阶段不重算**：续批改 `--model`、`--split-length-scale`、`--llm-difficulty` 等只影响尚未跑到的阶段；想重算须先按上方清理表删产物。
  - **覆盖原队列并持久化**：对原 `queue.jsonl` 已有项，续批命令行**显式写出**的选项会**覆盖已记录的值（包括当初 `tasks.jsonl` 行内写死的值）**并写回 `queue.jsonl` 持久生效（未写出的保留原记录）；**但**续批期间经 `control.jsonl` 新追加的行仍遵循「行内覆盖命令行」。并发参数始终以本次命令行为准。
  - **`control.jsonl` 不改管线参数**：对已有项只支持改 `priority` 和 `drop`。
- **推进 `--stage` 会重跑已完成项**：续批时若显式把 `--stage` 向后推（如 `raw-srt` → `final-srt`），**原本已完成的任务也会重新入队**跑后续阶段并消耗 LLM 额度（启动时打印重新纳入数量）。
- **拒绝规则与控制指令重放**：
  - **超过 7 天**的限制只约束不带 ID 的 `--resume-batch` 自动挑批，显式给批次 ID 即可续跑；**正在运行中的批次**与**更换了工作目录的批次**即使给 ID 也会被拒绝。
  - `control.jsonl` 中断前未生效的指令在下次续跑时继续执行（已生效的不重复）；停机后也可先往 `control.jsonl` 追加行再跑 `--resume-batch`。
  - 不要用已有未完成批次的 `--batch-id` 新开一批（不能与 `--resume-batch` 混用）：会打 `Warning:` 并**用本次新输入替换原有的 `queue.jsonl`**。
  - 旧批次掉出 50 条登记上限（`batches.json`）时，直接 `finesub --manifest out/batch/<批次 ID>/queue.jsonl` 另起一批接着跑即可。

### 日志与事件文件

- `out/batch/<批次 ID>/batch-status.jsonl`：各阶段起止、重试与调度事件（多输入默认生成；单输入仅在显式传 `--batch-id` 时写入）。
- `logs/run-<时间>-<任务名>.log`（安装版在 `%LOCALAPPDATA%\FineSub\user-data\logs\`，源码运行在仓库根 `logs/`）：每项任务独立的完整日志，**恒定 verbose 级别**（与 `--log-level` 无关）。最多保留最新 100 份，且**只在每次运行开始时清理一次**（单批超 100 项不会中途删本批日志）。

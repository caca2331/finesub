# MLX refine 后端

Apple Silicon 的实验性本地 Whisper 后端使用 `mlx-whisper==0.4.3`、`mlx==0.32.2`。
安装仅走源码安装流程；Windows 托管运行时和 checkpoint 兼容键保持上游定义。

解码时保存选中 token 的概率、alignment heads cross-attention、终止状态和真实帧边界，
交给共享 WT refine 逻辑产生词、confidence 与 alignment_events。
trace 与分段对账失败时，仅该窗口改用 teacher-force 对齐，并记录次数与原因。
分段与 seek 和 CT2 后端一致：撞上解码长度上限的未闭合尾段保留并整窗前进；
由 EOT 结束的尾段照上游，跟在完整段后面就丢掉、回到最后一个词的结尾重解，独占一窗时就是这一窗唯一的段。
两种结尾靠 trace 里有没有 EOT 区分。
MLX 按词尾续解时，若只剩一个 10 ms 的 mel 帧，不足一个 20 ms 的时间戳步长，
就结束当前音频片段，避免对补零部分解码并产生跨组倒序。首窗不受此限制。
这一处与 CT2 后端不同：CT2 走 faster-whisper 的同一个 seek 循环、没有这道防护，
组末同样只剩一帧时会照常补零解码；这种情况罕见，倒序目前只在 MLX 上观察到过。

当前移植版本仅声明已实现的解码能力；未知选项在入口拒绝。
CPU 运行使用 patched CTranslate2；缺少其 trace 扩展必须报错。
运行版本从已安装包读取，模型 revision 和 trace 来源只进入 metadata。

Apple Silicon 的 `auto` 使用 `standard` 档；MLX 识别会提示该平台为实验状态。
识别之后的 Qwen 裁判也在 GPU 上（torch 的 `mps`，float32），等 Whisper 放掉再加载：边解码边预载不省时间，峰值多 1.5 GiB。
其余阶段在哪跑见 [`gpu-profiles.md`「厂商：AMD 与 Apple」](gpu-profiles.md#厂商amd-与-apple2026-09-17)。任务切换后端续跑时保留已有 partial，
只记日志并在 aligned metadata 的 `backend_history` / `backend_note` 留下来源记录；
旧 partial 没有这条记录时按 `fw-refine` 记（此前只有这一个后端），同一后端续跑不留 note；来源记录不进兼容键。
stable 的补救按 aligned 记的后端重听，但这次运行不走 MLX 时（显式 CPU、没有 MLX 的机器）改用同一模型的 CT2 版；
只有默认模型有 CT2 版，别的 MLX 模型：补空档与行内补漏在 `auto` 下跳过并告警、`on` 下报错，坍缩行退回只用拉长修（告警）。

开发对照可用 `FINESUB_ASR_BACKEND=auto|fw-refine|mlx-refine`；显式 `--device cpu`
或 `--gpu-tier cpu` 优先走 CT2 CPU。该开关供开发者验收使用，用户入口仍是既有 `--asr`。
默认模型为 `mlx-community/whisper-large-v3-turbo`，revision 由模型清单固定；
权重通过 `hf_weights.prepare()` 统一下载、路由与校验。
源码适配对象为 MIT 许可证的 mlx-whisper 0.4.3 `decoding.py`、`timing.py`、
`transcribe.py`；seek loop 的有界替换与内部接口均在启动时核查，不追踪上游 main。

## 验收状态

入场验收还需同机 patched CT2 CPU 与 MLX 的差异报告，包含至少一段 30 分钟素材、
实际软件版本、词覆盖与边界误差及 refine 回退率。refine 回退只统计非主动强制的 teacher-force 窗口。
读回退率时要知道：完整段之后跟一个由 EOT 结束的尾段时，CT2 的 trace 比分段多出一个 span，
整窗退回 teacher-force 并计入回退；MLX 在这类窗口上不为尾段建 span，走 one-pass。

# agent-tasks：写给 agent 的专用任务包

这里每个子目录是**自带独立脚本或维护者专用**的重型任务流程，给在源码仓库里工作的 agent 读。

> **常规操作 FineSub（包括跑管线、调参、重跑清理、批量控队、配置路由/自定义模型，以及 `knowledge ingest` 资料吸收）**不在这里——统一归入 [`docs/manual/reference/`](../docs/manual/reference/index.md)（同时覆盖安装版与源码版，并发布到在线文档站）。

从 2026-09-01 起这些任务包不再依赖任何 harness 的「skill」注入机制——**没有谁会把它们自动塞进你的上下文**。你自己按下面这张表判断手上的任务对不对得上，对得上就把那份 `SKILL.md` **整份读完**再动手；它们写的是判据、边界和「不要做什么」，跳着读会漏掉后者。

## 有哪些

| 目录 | 什么时候读它 |
| --- | --- |
| [`run-audit/`](run-audit/SKILL.md) | 审查/诊断已经跑完的纠错翻译 run、reference_ingest run 或知识库健康：schema 违规、提案与反馈合规、成品字幕的成类问题、harness 运行时异常（重试链、双提交覆盖）。⚠ 目标若是「在固定测试床上改 prompt 并验收」，别用它代替迭代——读 `docs/prompt-iterate.md` 与 `tools/session_replay` |
| [`feedback-pack/`](feedback-pack/SKILL.md) | 把跑完的任务打包成一个 zip 放到用户桌面，供他们**自己**发给开发者：报 bug（带人声轨的完整现场）或贡献素材（只收有精修字幕的任务，不带音频）。⚠ 它只产出文件、给路径——**绝不替用户发出去**；诊断问题本身是 `run-audit` |
| `release/` ⚠ | 发布新版本的完整流程：版本 bump、orphan `main` 快照与 CI 把关、GitHub Release、PyPI |
| `prompt-coldread/` ⚠ | 冷读各 LLM 会话里模型实际看到的 prompt：渲染、派 agy 盲读与对照、按台账只复审改动 |
| `quality-compare/` ⚠ | 设计、执行、读数或汇报一次质量对比实验（A/B、验收、换 prompt / 模型 / 路由、加减组件）：主文件是流程与 owner 已定的判法，设计、冒烟、报告各一份，每个阶段有一道脚本关卡（`gate.py`），没过不进下一步 |

⚠ 带 ⚠ 的几份是**维护者专用**，由 `scripts/publish-main.ps1` 从每次公开快照里剥掉，所以公开仓库里没有它们（`release/` 在 `main` 的全部历史里也从未有过，2026-09-01 核实）。这里只列名字不给链接——公开树里点不开的链接比没有更糟。在本仓库的工作副本里它们就在同名目录下。

## 约定（要加新的就照这个来）

- 一个目录一件事，主文件叫 `SKILL.md`，开头是 YAML frontmatter：`name` 与 `description`。**`description` 要写「用户说什么话时该读它」**，而不只是功能摘要——它是唯一的路由依据。
- 需要脚本、参考资料、评测就放同目录的 `scripts/`、`references/`、`evals/`；`SKILL.md` 里用**仓库根起算**的相对路径引用它们（例：`agent-tasks/run-audit/scripts/...`）。
- 评测这些说明时只跑「带说明」的一臂，用户说「跑评测」才跑（owner 2026-07-10）。理由：评测重（run-audit 一次约 4 个子代理、十几万 token），断言级的通过率又分不出好坏；子代理还可能按 `AGENTS.md` 的任务表自己读到这些文件，「不带说明」的基线难保干净。
- 只写这件事本身。契约细节归 `docs/` 的 owner 文档，这里引用、不复制——复制出来的那份迟早和真相分家。
- 每份都要有「不要做什么」/ 边界那一段。这类文档最贵的价值在那里。

## 与 `docs/` 的分工

`docs/` 回答「这个东西是什么、契约是什么」；`docs/manual/reference/` 回答「如何精确调用与配置 FineSub」；这里回答「要做这件带脚本/维护者专用的重型任务，按什么顺序、用什么判据」。
用户向的 Agent 使用说明与 Prompt 示例在 [`docs/manual/guide/use-with-agent.md`](../docs/manual/guide/use-with-agent.md)。

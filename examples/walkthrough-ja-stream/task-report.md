# Task Report

> **演示样板**：本文件按 FineSub 真实的 `task-report.md` 格式编写；以下耗时、调用次数、token 统计与模型标识均为示意数据，不对应某次真实运行。

- Task id: demo-ja-stream-20260401
- Retained artifact records: 6

## Outputs
- raw_srt: `out/demo/demo-raw.srt`
- corrected_srt: `out/demo/demo-corrected.srt`
- translated_srt: `out/demo/demo-translated.srt`
- final_srt: `out/demo/demo.srt`
- annotated_csv: `out/demo/demo-annotated.csv`

## Timing
- Vocal separation: 14.210s (ok)
- ASR: 22.840s (ok)
- Stabilization: 0.910s (ok)
- Raw SRT: 0.120s (ok)
- LLM harness: 58.360s (ok)
- Pipeline total: 96.440s

## Workers
- vocal separation: effective=1, profile limit=1
- ASR WT: effective=1, requested=1, profile limit=2

## LLM Round Timing
| Round | Wall | API | Attempts | Retries | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| prepare | 11.420s | 9.810s | 1 | 0 | ok |
| correction:win-001 | 19.650s | 18.210s | 1 | 0 | ok |
| correction:win-002 | 18.140s | 16.920s | 1 | 0 | ok |
| knowledge_update | 9.150s | 8.340s | 1 | 0 | ok |

## API Call Counts
- llm_correction: 2
- llm_knowledge_update: 1
- llm_prepare_delivery: 1

## LLM Token Usage
- prepare (1 calls): uncached_input_tokens=2410, cached_input_tokens=0, cache_write_input_tokens=0, total_input_tokens=2410, thinking_tokens=620, output_tokens=480, total_output_tokens=1100
- correction (2 calls): uncached_input_tokens=6760, cached_input_tokens=3120, cache_write_input_tokens=0, total_input_tokens=9880, thinking_tokens=2120, output_tokens=3230, total_output_tokens=5350
- knowledge update (1 calls): uncached_input_tokens=3180, cached_input_tokens=0, cache_write_input_tokens=0, total_input_tokens=3180, thinking_tokens=510, output_tokens=420, total_output_tokens=930
- task total (4 calls): uncached_input_tokens=12350, cached_input_tokens=3120, cache_write_input_tokens=0, total_input_tokens=15470, thinking_tokens=3250, output_tokens=4130, total_output_tokens=7380
- correction retries: 0; split retries: 0

## Session Token Totals
| Session | Total input | Total output | Thinking | Visible output | Unanswered attempts |
| --- | ---: | ---: | ---: | ---: | ---: |
| research | 2410 | 1100 | 620 | 480 | 0 |
| correction | 9880 | 5350 | 2120 | 3230 | 0 |
| knowledge | 3180 | 930 | 510 | 420 | 0 |
| **task total** | 15470 | 7380 | 3250 | 4130 | 0 |

- Each row is one LLM session: its answer plus any attempt that spent tokens without one (a fallback's earlier target, a rebuilt conversation, a call that failed). A pseudo-conversational agent session is metered as a whole, so it is a row of its own and its windows read zero. Input/output come from provider usage metadata, not from summing component estimates in the exchange header. Thinking reads 0 for a CLI that does not count it apart (`n/a` in the provider table): its Visible output holds it.

## Provider Token Totals
| Provider tier | Model | Calls | Unanswered attempts | Input (total) | of which cached | of which cache write | Visible output | Thinking |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GEMINI_FREE | gemini/gemini-2.5-flash | 4 | 0 | 15470 | 3120 | 0 | 4130 | 3250 |
| **task total** | | 4 | 0 | 15470 | 3120 | 0 | 4130 | 3250 |

- Input is the full prompt side with the cache reads and cache writes called out, because the three are priced differently (a write costs more than plain input on some providers) -- and because a provider that reports only a total then reads as a total rather than as zero. The token columns include the unanswered attempts. Thinking `n/a`: that CLI does not count thinking apart from its answer, so Visible output holds it. Local-agent tiers are metered by subscription, not per token; their rows are for cache and context accounting.

## Token Estimate Calibration
- No calibration samples were retained.

## Fallbacks And Warnings
- No fallback was recorded in retained artifacts.

## Postprocess
- profile 0: steps 3→4→1→2, 42 segments, overlaps 1, duration 3, flash 1, punctuation 8, trimmed 1

## Knowledge
- knowledge update chunk 1: 4 applied, 1 skipped

## Suggested Review
- Review lines around correction retries, split windows, search failures, and any fallback noted above.
- If IP/proxy risk-control warnings appear, retry from a clean network path before treating them as quota failures.
- If Gemini File 403 errors appear, rerun the same command: uploads are not reused across runs, so the media is uploaded afresh and committed windows are kept; nothing needs deleting.

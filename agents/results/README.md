# Results in git

| Folder | What | Made by |
|---|---|---|
| `evals/` | One folder per eval run: `summary.md`, `results.csv` | `evals/run_eval.py` |
| `bench/` | Speed tests: the servers (`*_coder*.json`), the processor at several clock limits (`clock_*.md`) | `evals/bench_server.py`, `evals/bench_clock.py` |
| `agent_runs/` | The first agent runs, complete | copied by hand |
| `batches/`, `ideas/`, `scout/`, `checker_test/` | Evidence of the idea batches, the literature scout and the checker test | `tools/export_runs.py --write` |
| `improve/`, `improve_own/` | Step 10, the first night and the runs since Dec 22: every idea with its scores and the clock limit (`history.jsonl`), the best method (`best.py`), ideas that wait for the next block (`waiting.json`), experts against the general writer (`experts.md`) | `step10_improve.py` |
| `locked_log.md` | Every look at the 27 locked children | `step10_improve.py --final` and by hand |
| `improve_runs/` | Step 10: transcripts and the versions that were scored | `tools/export_runs.py --write` |
| [`../experiments/cloud_ideas/models/`](../experiments/cloud_ideas/models) | The same files for Haiku, Sonnet and Opus in the place of Qwen, [side by side](../experiments/cloud_ideas/comparison.md) | `experiments/cloud_ideas/compare.py` |
| `page_data.json` | Numbers of the results page that no file holds yet | by hand |

Everything else of a run stays in `runs/` on the PC.

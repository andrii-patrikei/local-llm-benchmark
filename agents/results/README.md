# Results in git

| Folder | What | Made by |
|---|---|---|
| `evals/` | One folder per eval run: `summary.md`, `results.csv` | `evals/run_eval.py` |
| `bench/` | Speed tests of the servers | `evals/bench_server.py` |
| `agent_runs/` | The first agent runs, complete | copied by hand |
| `batches/`, `ideas/`, `scout/`, `checker_test/` | Evidence of the idea batches, the literature scout and the checker test | `tools/export_runs.py --write` |
| `improve/` | Step 10: every idea with its scores (`history.jsonl`), the best method (`best.py`), looks at the locked children | `step10_improve.py` |
| `improve_runs/` | Step 10: transcripts and the versions that were scored | `tools/export_runs.py --write` |
| `page_data.json` | Numbers of the results page that no file holds yet | by hand |

Everything else of a run stays in `runs/` on the PC.

# Tests

```bash
cd agents
python -m pytest            # about 2 minutes, no GPU, no models
```

| File | What it checks |
|---|---|
| `test_som_lab.py` | the benchmark numbers (QE 0.3706, TE 0.0267, 35/40, purity 0.9667), fair init options, metrics on tiny hand-made examples |
| `test_llm.py` | API key cleaning, thinking blocks, tool calls (native and as text), server info |
| `test_toolbox.py` | run_python (ok, error, timeout), read_file and view_image stay inside the run folder |
| `test_sandbox.py` | the bubblewrap command, no secrets in the sandbox, memory cap, timeout; on Linux with bubblewrap also the real self-test |
| `test_agent.py` | full runs against a fake Qwen: review OK, a major issue triggers one correction round, minor issues do not, nudges, the step limit |
| `test_evals.py` | the hypothesis set and reviewer cases are well formed; scoring counts correctly; dry runs |
| `test_som_core.py` | the compiled loops give the same maps as NumPy, bit for bit |
| `test_movement_lab.py` | same 648 predictions as the R code of movement_classification_v2026 on every feature set; no child on both sides; the scorer's rules; every child compared with itself |
| `test_improve.py` | step 10: the judge gives no labels and closes the shortcuts (row order, other test rows, dice, fitted numbers); a promising idea gets more seeds; an idea in other words is not built again; a full run with a fake model; the control without a model |
| `test_roles.py` | expert roles: at least three per field and of the same length, fair turns, the comparison with the general writer, both quick tests of step 11, a run of step 10 in which the builder is not told who had the idea |
| `test_evals_v2.py`, `test_evals_movement.py` | the harder claim sets; their answers are recomputed on other seeds |
| `test_plot_exam.py` | the eye test: good plots pass the code check, each planted mistake changes the picture, counting with a model that sees everything and a blind one |
| `test_code_exam.py` | the code exam: the right programs pass in every language that is installed, 21 planted mistakes are found, also those in a picture that looks good; the tools of the builder stay in their folder; a whole exam with a fake model |
| `test_review_exam.py` | the review exam: right programs are right, each hidden mistake runs and is wrong, nothing gives it away; counting with a good, a blind and a harmful reviewer |
| `test_hard_exam.py` | the hard exam: the key passes, 40 planted mistakes are found (the quick half by default, `HARD=all` for all of them), the vote and the rule count right; a whole exam with a good, a blind and a harmful checker |
| `test_pair.py` | two languages: the comparison, all the ways it can end, a slow program is written anew, going on after a stop, a changed spec, the log; the precision example has the answers 36, 115 and 241 |
| `test_exam_script.py` | `exam.sh` starts the right model, waits, stops it at the end and with Ctrl+C, and never touches one that is already running |
| `test_phone.py` | the PC on the phone: only the owner gets an answer; a prompt becomes a program that runs again from zero; Stop, changing models, big jobs, the evals behind the buttons; files of a model cannot do anything on the page. With `standin_model.py` in the place of llama-server |
| `test_everyday.py` | the everyday chat: answers word by word, Stop, photos, long chats, errors in plain words; the online check with its limits (which words leave the laptop, never more than the free searches), notes; a hard job goes to the real program of `phone/` and comes back; the laptop works without the PC; only the owner gets an answer |
| `test_batch.py`, `test_ideas.py`, `test_compare*.py`, `test_checker_test.py`, `test_scout.py` | steps 5b, 6, 9 and 8, comparing idea runs and eval runs |
| `test_rag_hybrid.py`, `test_zim_search.py`, `test_openalex.py`, `test_notebook.py`, `test_lead_rag.py` | library search and step 7 |
| `test_real_exam.py` | the real test: the key comes out again in Python and C++, the texts name exactly the results of the key, right, open and wrong with a green light are told apart, a whole test with a fake model, the rule |
| `test_help_exam.py` | the help exam: the four texts name only tools that exist, the builder can search only if it has a library, its first file waits for two searches, a search never ends its work, the chance of luck is the same as counted by hand, the rule, a whole exam with a fake model that needs the long text |
| `test_results_page.py`, `test_export_runs.py` | the results page is complete and needs no other files; exported evidence has no private addresses |

`conftest.py` has the fake server: a tiny OpenAI-compatible HTTP server whose answers come
from a Python function, so every path of the agent can be tested without a model.
GitHub Actions runs all of this on every push (`.github/workflows/agents-tests.yml`).

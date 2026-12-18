# Tests

```bash
cd agents
python -m pytest            # ~20 s, no GPU, no models
```

| File | What it checks |
|---|---|
| `test_som_lab.py` | the benchmark numbers (QE 0.3706, TE 0.0267, 35/40, purity 0.9667), fair init options, metrics on tiny hand-made examples |
| `test_llm.py` | API key cleaning, thinking blocks, tool calls (native and as text), server info |
| `test_toolbox.py` | run_python (ok, error, timeout), read_file and view_image stay inside the run folder |
| `test_sandbox.py` | the bubblewrap command, no secrets in the sandbox, memory cap, timeout; on Linux with bubblewrap also the real self-test |
| `test_agent.py` | full runs against a fake Qwen: review OK, a major issue triggers one correction round, minor issues do not, nudges, the step limit |
| `test_evals.py` | the hypothesis set and reviewer cases are well formed; scoring counts correctly; dry runs |

`conftest.py` has the fake server: a tiny OpenAI-compatible HTTP server whose answers come
from a Python function, so every path of the agent can be tested without a model.
GitHub Actions runs all of this on every push (`.github/workflows/agents-tests.yml`).

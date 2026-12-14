# Agents: a two-machine research team on the SOM benchmark

[Back to README](../README.md)

The benchmark tested **one** model writing and checking code. This folder turns the
same SOM task into a small **multi-agent system** across two machines:

| Role | Model | Machine | Job |
|---|---|---|---|
| Researcher | Gemma 4 E4B (UD-Q4_K_XL), 5 parallel slots | Laptop, RTX 3070 8 GB | Proposes testable hypotheses |
| Coder / checker | Qwen4-35B-A3B (ISTA IQ3_XXS) | PC, RTX 4070 Ti SUPER 16 GB | Writes and runs a test for each hypothesis |
| Orchestrator | Python (`openai` client) | Either | Sends tasks, runs code, logs everything |

The rule is the same as in the benchmark: **don't trust the model, trust the test.**
A hypothesis only counts when code has checked it and printed the numbers.

## How it works (step 2: one hypothesis)

```
Gemma: "A 10x10 grid uses under 70% of its nodes"   (hypothesis + measurable prediction)
   |
Qwen:  test.py using som_lab, several seeds, prints RESULT: {verdict, evidence, numbers}
   |
Runner: runs test.py in runs/<time>_<slug>/ with a time limit
   |
record.json: hypothesis, code, output, verdict, tokens, t/s, timings
```

`som_lab.py` is the benchmark's reviewed SOM (`code/som_python_v5/som_iris.py`) made
importable and parameterised (grid size, steps, decay, seed). With the defaults it
reproduces the benchmark run **bit for bit** (QE 0.3706, TE 0.0267, 35/40 nodes,
purity 0.9667). Check with `python som_lab.py`.

## Setup

Both servers run `llama-server` with the same `--api-key`, connected over Tailscale.
Start scripts: `~/start_qwen.sh` on the PC, `start_gemma.bat` on the laptop.

```bash
pip install openai numpy
cp config.example.json config.json      # then edit: the two 100.x addresses
```

The API key is read from `LLM_API_KEY`, or `api_key` in `config.json`, or the file in
`api_key_file` (default `~/.llm_key`; on Windows for example `"D:/SOM/llm_key.txt"`).
`config.json` is in `.gitignore`, so the key never reaches GitHub.

## Run

```bash
python step2_one_hypothesis.py --dry-run          # no LLMs: checks the runner works
python step2_one_hypothesis.py                    # real run
python step2_one_hypothesis.py --role "skeptical statistician"
```

Settings that matter:
- Gemma runs with **thinking off** (`enable_thinking: false` in `config.json`). In the
  first connection test, thinking used up all 80 tokens and the answers came back empty.
- Qwen keeps the server's reasoning on; its thinking is saved separately in `record.json`.

## Safety

`test.py` is written by a model and runs as your user, inside its own run folder.
That is **not** a real sandbox. The coder prompt forbids files outside the folder,
network and installs, and there is a time limit, but read `test.py` if in doubt.
A container (Docker) is on the roadmap.

## Roadmap

1. Both servers reachable over Tailscale, 5 parallel Gemma slots (done: 5 requests in
   1.7 s vs 8.2 s one by one, ~48 t/s each)
2. **One hypothesis, one test, one verdict** (this script)
3. Retry loop: send errors back to Qwen to fix its script
4. Five researcher roles in parallel, results table, status page
5. Kiwix search tool for the researchers
6. EmbeddingGemma meaning-based search (RAG) over the offline docs
7. Benchmark: Qwen alone vs 5x Gemma E4B vs 1x Gemma 26B A4B

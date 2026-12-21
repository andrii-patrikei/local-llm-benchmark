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

## Folder layout

`agents/` holds what is small and worth keeping in git. Everything big, downloaded or
secret lives next to the repo in the `LLMs` folder (`~/LLMs` on the PC, `D:\LLMs` on the laptop):

```
LLMs/
├── kiwix/                 ZIM files (not in git)
├── indexes/               built search indexes (not in git)
├── servers/               start scripts in use + llm_key.txt (not in git)
└── local-llm-benchmark/   this repo
    └── agents/
        ├── config.*.example.json   templates; config.json is per machine, not in git
        ├── llm.py, som_lab.py, fractal_lab.py, sandbox.py, step2_one_hypothesis.py, step5_agent.py
        ├── tasks/         one folder per problem (som_iris, fractals)
        ├── evals/         test sets with known answers + runners
        ├── requirements.txt
        ├── data/          small datasets (iris.csv)
        ├── rag/           meaning-based search over the ZIMs
        ├── prompts/       versioned instructions per role
        ├── experiments/   one file per setup
        ├── servers/pc/, servers/laptop/   server profiles (copy to LLMs/servers/)
        ├── tests/         automatic checks
        ├── runs/          one folder per run (the evidence)
        └── results/       all_runs.csv, one row per run
```

Unsloth Studio and the models stay where Studio put them (`~/.unsloth` on the PC,
`D:\SOM\Unsloth` on the laptop).

## Setup

Both machines use the **same folder layout**, so paths in the docs work on either one:

| | PC (Ubuntu) | Laptop (Windows) |
|---|---|---|
| Root | `~/LLMs/` | `D:\LLMs\` |
| This repo | `~/LLMs/local-llm-benchmark/` | `D:\LLMs\local-llm-benchmark\` |
| Kiwix ZIM files | `~/LLMs/kiwix/` | `D:\LLMs\kiwix\` |
| Start scripts + API key | `~/LLMs/servers/` (`start_qwen.sh`, `llm_key.txt`) | `D:\LLMs\servers\` (`start_gemma.bat`, `start_embed.bat`, `llm_key.txt`) |
| Config (not in git) | `agents/config.json` from `config.pc.example.json` | `agents\config.json` from `config.laptop.example.json` |

The start scripts live in the repo under `servers/pc/` and `servers/laptop/`; copy them
to the machine's `LLMs/servers/` folder. Unsloth Studio and the models stay where
Studio installed them (`~/.unsloth` on the PC, `D:\SOM\Unsloth` on the laptop). Both servers run `llama-server` with the same
`--api-key`, connected over Tailscale.

```bash
pip install -r requirements.txt
cp config.pc.example.json config.json   # or config.laptop.example.json; then edit the 100.x addresses
```

The API key is read from `LLM_API_KEY`, or `api_key` in `config.json`, or the file in
`api_key_file` (default `~/LLMs/servers/llm_key.txt`). The same key must be in both
machines' `llm_key.txt`; restart the servers after changing it. `config.json`, ZIM files
and built indexes are in `.gitignore`.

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

## Step 3: meaning-based search (RAG) over the offline library

`rag/` adds search by **meaning** over the Kiwix ZIM archives (Stack Exchange, DevDocs).
Kiwix's own search matches keywords; this one finds "sensitive dependence on initial
conditions" when you ask about "chaos".

| Part | What it does |
|---|---|
| EmbeddingGemma 2 | Turns text into 768 numbers that capture its meaning. Laptop, `servers/laptop/start_embed.bat`, port 8083 |
| `rag/zim_text.py` | Reads HTML articles out of ZIM files with `libzim` (no Kiwix app), strips menus and scripts |
| `rag/build_index.py` | Picks articles by keyword, splits them into ~220-word chunks, embeds them, saves the index |
| `rag/search.py` | Command-line search, to check an index finds sensible things |
| `--rag` in the step 2 script | Researcher and coder each get the top passages in their prompt; `record.json` logs which ones |

```bash
pip install libzim
python -m rag.build_index --zim /path/stats.stackexchange.com_en_all.zim \
    --keywords-file rag/keywords_som.txt --scan-only           # count matches first
python -m rag.build_index --zim /path/stats.stackexchange.com_en_all.zim \
    --keywords-file rag/keywords_som.txt --max-articles 3000 --out ../../indexes/som_stats
python -m rag.search ../../indexes/som_stats "why does quantization error go up"
python step2_one_hypothesis.py --rag ../../indexes/som_stats
```

The index (`vectors.npy` + `chunks.jsonl` + `meta.json`) is self-contained: after building,
the ZIM files are not needed for searching. A whole Stack Exchange site is millions of posts,
so indexes start from a keyword-filtered subset.

## Safety

`test.py` is written by a model and runs as your user, inside its own run folder.
That is **not** a real sandbox. The coder prompt forbids files outside the folder,
network and installs, and there is a time limit, but read `test.py` if in doubt.
On Linux the agent's scripts run in a bubblewrap sandbox (see Step 5).

## Step 5: Qwen as an agent with tools

`step5_agent.py` turns the coder into an agent. Instead of writing one script, Qwen works
in a loop and picks a tool each turn:

| Tool | What it does |
|---|---|
| `run_python(code)` | runs a script in the run folder, returns output and errors |
| `search_library(query)` | meaning-based search in the offline library (with `--rag`) |
| `read_file(name)` | reads a file in the run folder (som_lab.py, earlier scripts) |
| `submit_verdict(...)` | final answer, ends the loop |

So it can reproduce the baseline, run a test, see an error, fix it and run again.

Its system prompt is `prompts/coder_agent_v5.1.md`: the lessons from the benchmark's v5.1
instructions (`docs/INSTRUCTIONS.md`), cut down to what applies here, plus one new rule from
the first agent runs: if it writes its own training loop, it must first reproduce `som_lab`
exactly (same weights), keeping the same random draws. Use `--coder-prompt builtin` for the
short prompt, or any other file, to compare prompts. The prompt name and a hash go into
`record.json`.

`som_lab.train_som` has an `init` option (`"data"` = benchmark default, `"uniform"`,
`"normal"`, `"pca"` or an array). The sample order depends only on the seed, so inits are
compared fairly. First finding: with this schedule (sigma starts at 3.0), every start gives
**the same final map up to a mirror flip** (10 of 10 seeds), so the start does not matter. A step
limit (`--max-steps 10`) and a time limit per script (`--timeout 60`) keep it bounded.
Each run folder gets `transcript.md` (easy to read), `record.json`, `messages.json` and
every script it ran in `scripts/`.

```bash
python step5_agent.py --dry-run                     # no LLMs: scripted fake agent
python step5_agent.py --role "physicist" --rag ../../indexes/som_stats
python step5_agent.py --hypothesis "A 4x4 grid gives higher purity than 8x5"   # skip Gemma
```

### Reviewer and correction round

After `submit_verdict`, a **reviewer** checks the verdict text sentence by sentence
against every script and output (`prompts/reviewer_v1.md`): numbers with the right
meaning (per seed vs total, nodes vs samples), method names that match the code, rows vs
columns, explanations that were actually tested, and whether the verdict follows from the
hypothesis's exact wording. It is the same Qwen server with different instructions and
no tools. If it finds problems, Qwen gets one correction round (up to `--fix-steps 4`
tool calls) and the new verdict is reviewed again. `record.json` keeps both verdicts and
both reviews. `--no-review` turns it off.

Why: in the first agent runs every measured number was right, but the explaining text had
slips (a total over 21 seeds reported per seed, Manhattan called Chebyshev, rows called
columns, an untested "because"). That is what the reviewer is for.

With `--vision`, Qwen must describe every image it views (what it shows, whether it
matches the numbers, what is wrong with the figure), fix and re-view it if needed, and
report what it saw in `figure_notes`. Legends go outside, empty and mixed cells must be
visible.

### Tasks: more than one problem

The pipeline is not tied to the SOM. Each problem is a folder in `tasks/`:

| File | What |
|---|---|
| `task.json` | name, files copied into each run folder, the lab module, its eval set, library search angles |
| `context.md` | what every agent knows (rules, baseline facts) |
| `findings.md` | optional: what the team already found out; hidden during evals because it holds answers |
| `api.md` | the lab module's functions, as the coder sees them |
| `coder_notes.md` | rules for this problem (baseline check, timings, pitfalls), added to the generic coder prompt `coder_agent_v6.0.md` |
| `vision_notes.md`, `review_notes.md` | optional plot rules and extra reviewer checks |

| Task | Lab | Eval set |
|---|---|---|
| `som_iris` | `som_lab.py` (the benchmark SOM) | `evals/hypotheses_v1.json`, 13 items |
| `fractals` | `fractal_lab.py` (Mandelbrot and Julia escape counts, float32/float64/decimal) | `evals/fractals_v1.json`, 13 items |

```bash
python step5_agent.py --task fractals --hypothesis "c = 0.26 stays bounded for 1,000 iterations"
python evals/run_eval.py --set evals/fractals_v1.json
```

The fractal set has traps a careless agent falls into: the image is not *exactly*
symmetric (2 of 160,801 pixels differ because `numpy.linspace` is not mirror-exact), float32
already changes 12% of pixels at a width of 0.01, and c = -2 never escapes (|z| stays at
exactly 2 and the rule is > 2). `tests/test_tasks.py` recomputes the whole answer key.

### Code check: verdict vs parts

Some mistakes code can catch with certainty, so code does it, not a model: if the
verdict contradicts the agent's own parts list (SUPPORTED with a part marked "partly" or
"no", REJECTED with every part "yes", ...), that is a major issue and triggers the
correction round, even if the reviewer called it minor or `--no-review` is set. Found in
the first eval: on `setosa_corner` Qwen answered SUPPORTED while marking one part
"partly", and the reviewer flagged it only as minor. Prompts `coder_agent_v5.3.md` and
`reviewer_v3.md` also ask for words in their normal, strong meaning ("a corner region"
is not "touches a corner").

### Several agents at once

One Qwen server, several chats: `--parallel 4` gives 4 slots that share the loaded model
and one 262K-token context pool. Each chat is its own agent (own conversation, tools, run
folder, sandbox). Settings that keep this safe:

- `--max-context 60000` (default): token budget per run; when it is reached the agent must
  submit its verdict. 4 runs x 60K fit in the 262K pool.
- Scripts run at low CPU priority (`nice 10`) with 2 threads each, because the server
  itself uses the CPU for the MoE experts kept in RAM.
- `python evals/run_eval.py --jobs 4` runs eval items 4 at a time.
- `python evals/bench_server.py [--cpu-load 4]` measures speed with 1, 2 and 4 chats, short
  and long histories, with and without busy scripts. It also works for any other server
  (`--role researcher`, or `--url`).

### Performance: measured on the PC (Dec 18)

Setup: Qwen4-35B-A3B IQ3_XXS (MoE, experts in system RAM, the rest on an RTX 4070 Ti SUPER
16 GB), llama-server with MTP drafting, `--parallel 4`, 262K shared context pool, Ryzen 9
9950X. Each request writes exactly 400 tokens (`bench_server.py`, `ignore_eos`); every
prompt is new, so nothing comes from the cache (the worst case).

**Several chats at once (262K pool)**

| Chats | History | Writing, each chat | Writing, all chats | Wall time |
|---|---|---|---|---|
| 1 | 2K | 168 t/s | 168 t/s | 4.0 s |
| 2 | 2K | 105 t/s | 210 t/s | 6.1 s |
| 4 | 2K | 70 t/s | **280 t/s (1.7x)** | 10.5 s |
| 1 | 30K | 163 t/s | 163 t/s | 14.0 s |
| 2 | 30K | 63 t/s | | 28.1 s |
| 4 | 30K | 27 t/s | | 57.0 s (no gain) |

- Short histories: 4 chats give 1.7x the output of one. Not 4x, because each chat's next
  word needs different MoE experts, which sit in slow system RAM, so little is shared; and
  the single-chat speed already includes the MTP speed-up, which helps less on a busy GPU.
- Long new histories: no gain at all. Reading the history (about 2,600 t/s for one chat)
  already fills the GPU, so four chats just read one after another.
- Real agent turns are closer to the short case: the server reuses each chat's cached
  history and reads only the new part (the last script and its output).

**Busy scripts on the CPU:** with 4 low-priority scripts running (`--cpu-load 4`), writing
speed was unchanged (162 / 108 / 70 t/s for 1 / 2 / 4 chats). The GPU sets the pace; the
16-core CPU stayed mostly idle in the system monitor.

**Full evals, 4 agents at once (`--jobs 4`)**

| Task | One at a time | 4 at a time | Speed-up | Verdicts |
|---|---|---|---|---|
| SOM (13 items) | ~13 min | 9.0 min | **1.5x** | identical, 13/13 |
| Fractals (13 items) | ~12.6 min | 10.6 min | **1.2x** | identical, 13/13 |

No script timeouts; the largest context per run averaged about 8,500 tokens (budget 60K).
Fractal runs gain less: their scripts print more, so each turn adds more new text to read,
and the reviewer reads more (about 5,500 tokens per run vs 3,800 for SOM). Part of the gap
is also the last batch: 13 runs in groups of 4 leave one slow run alone at the end.

**Experiment: a bigger context pool (300K and 524K)**

| | 262K | 300K | 524K |
|---|---|---|---|
| Writing, 1 chat | 168 t/s | 136 t/s (-19%) | 59 t/s (2.8x slower) |
| Writing, 4 chats each | 70 t/s | 46 t/s (-34%) | 20 t/s (3.5x slower) |
| Reading a 30K history | 2,623 t/s | 2,290 t/s (-13%) | 1,080 t/s (2.4x slower) |
| 1 chat with 30K history | 14 s | 16.1 s | 36.5 s |

The cost starts right away: 15% more context (300K) already costs 20 to 35% of the speed,
most with 4 chats at once. At 262K the server keeps a 4.5 GB cache of frequently used MoE
experts on the GPU (`moe cache auto: ... cache budget 4559 MiB`); a bigger context takes GPU
memory from that cache first, so more words need the slow path through system RAM. At 524K
the cache is gone completely and whole layers move off the GPU.

The GPU stays full in every case (`--fit` leaves about 1 GB free), so the bigger context pool
took the place of model parts: the server log reported that the dense layers no longer fit
("not using a MoE cache") and moved a layer to the CPU, dropping the 4.5 GB expert cache.
Every word then makes a detour through system RAM, short requests included. The agents never
need it (peak about 25K tokens per run), so 262K is the right size for a 16 GB GPU: more
context does not add capacity, it takes it away from the model.

Memory note: with mmap, the expert weights show up as file cache (`free -h`: 9 GB used,
20 GB cache, 19 GB "available"), not as used memory. Under memory pressure Linux can drop
those pages and the server would re-read them from disk; `--load-mode none` (suggested in
the server log) keeps them in normal memory. Not tested yet.

### Measuring the pipeline (evals) and tests

| What | Command | Measures |
|---|---|---|
| Hypothesis test set | `python evals/run_eval.py` | 13 hypotheses with answers computed by hand-checked code (`evals/hypotheses_v1.json`): correct verdicts before and after review, tokens, time |
| Stability | `python evals/run_eval.py --repeats 3` | same, 3 runs per item |
| Reviewer test | `python evals/run_reviewer_eval.py` | 8 cases with real scripts and outputs, each with a correct verdict and one with a planted mistake: catch rate and false alarms |
| Unit tests | `python -m pytest` | everything above plus the sandbox and the loop, against a fake Qwen (no GPU); also on GitHub Actions |

Results go to `results/evals/<name>_<time>/` (`summary.md`, `results.csv`). Prompt versions
are files (`coder_agent_v5.1.md`, `v5.2`, `reviewer_v1.md`, `v2`), so a change is compared
on the same test set: `python evals/run_eval.py --tag v51 -- --coder-prompt prompts/coder_agent_v5.1.md`.
Each `record.json` stores the git commit and the server's model file and context size.

### Sandbox (run the agent on the PC)

On Linux, `sandbox.py` runs every script with **bubblewrap**, the same tool Unsloth Studio's
"high" sandbox uses: the script sees the real system read-only (all installed packages work),
can write only in its run folder, cannot see `/home` (no keys, no personal files), has no
network and a 3 GB memory cap. Windows has no bubblewrap, so run the agent on the PC; Gemma
is reached over Tailscale as before.

```bash
sudo apt install bubblewrap        # once (Unsloth may have installed it already)
python sandbox.py ~/LLMs/servers/llm_key.txt   # self-test: every line should say blocked/allowed, none "bad"
python step5_agent.py --role "physicist"       # --sandbox auto picks bubblewrap
```

`--vision` lets Qwen make matplotlib plots and look at them with a `view_image` tool (and use
`llm_tools.check_figure` if installed). Qwen needs its vision file: `start_qwen.sh` adds
`--mmproj` automatically if an `mmproj*.gguf` sits next to the model.

## Roadmap

1. Both servers reachable over Tailscale, 5 parallel Gemma slots (done: 5 requests in
   1.7 s vs 8.2 s one by one, ~48 t/s each)
2. One hypothesis, one test, one verdict (done; first real run: "20k steps lowers QE",
   SUPPORTED on 5/5 seeds, and Qwen found a confound on its own)
3. **EmbeddingGemma 2 meaning-based search over the offline library** (this step)
4. FunctionGemma 270M as a router: picks which tool or agent handles a request
5. **Qwen as a real agent with tool calling** (`step5_agent.py`): runs and fixes its own scripts, searches the library
6. Five researcher roles in parallel, results table, status page
7. Lead researcher (Gemma 4 26B A4B, mostly in laptop RAM) picks the follow-ups
8. Medical specialist: MedGemma on public medical data (research only, not clinical use)
9. Benchmark: Qwen alone vs 5x Gemma E4B vs 1x Gemma 26B A4B, and more

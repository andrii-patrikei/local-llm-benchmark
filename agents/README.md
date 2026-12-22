# Agents: a small research team on two home computers

[Back to the main README](../README.md) · [Results page with charts](https://andrii-patrikei.github.io/local-llm-benchmark/results/)

Local language models propose ideas, test them with real code, and review each other's work.
Everything that can be checked for certain is checked by plain code, not by a model. The rule
is the same as in the benchmark: **don't trust the model, trust the test.**

The team works on self-organizing maps (SOM): first on the iris flowers, now on real data from
my research, children's movement recordings
([Patrikei et al. 2026](https://doi.org/10.5507/ag.2026.004)).

## What came out

| Result | Numbers | Check it |
|---|---|---|
| **Compare every child with itself.** One step before the map: scale each feature over the child's own recordings, not over all children | The published map puts 92.4% instead of 73.4% of the recordings of unseen children into the right group. On 27 children set aside first: +19.4 points, better for all 27 | [child_zscore](experiments/child_zscore/report.md) |
| **A better way to read a trained map**: from the links between its nodes, and with ten small maps that vote | 86.6% and 88.1% with the old scale, 93.8% and 95.1% with the new one. Clustering without any map gets 94.0%, so the map is worth it as a picture, not for the accuracy | [movement_reading](experiments/movement_reading/report.md) |
| **A whole night of local models**: 389 ideas in 8 hours without me, 312 of them scored | One real gain, +0.7 points on new seeds. About as many small gains as random settings find. But the ideas that could not be built led to the first row | [Step 10](#step-10-the-team-improves-a-real-method) |
| **A forecast of forgetting** with nothing to tune: how much of its place does a class keep when it is no longer shown? | 359 settings, R² 0.993. 60 of them were forecast before they were run: R² 0.996 | [meanfield](experiments/meanfield/report.md) |
| **The team's own "no difference" findings were wrong**, 3 out of 3 | 30 to 40 random seeds were too few, 1,000 showed small but real effects | [findings_recheck](experiments/findings_recheck/report.md) |
| **Running code beats guessing** | Qwen guessed 9 of 13 known results, and got 13 of 13 by experiment. On 36 harder claims it got 33 right | [results/evals](results/evals) |
| **The reviewer is not worth its tokens** | On the 36 harder claims it corrected none of the 3 wrong verdicts and used as many tokens as the coder | same folder |
| **No model could foresee results** | 11 and 9 of 36 ideas right, "always rejected" gets 23 | results page |

**Who did what.** The local models wrote the ideas and the tests of the iris findings, and the 389
ideas of the night. Claude, a cloud model that is not part of the running system, wrote much of the
code with me, and proposed and ran the experiments on reading the map and on forgetting. The first
row of the table is shared: Qwen proposed nearly this step three times (ideas 523, 667 and 675, ranks
within the child), but the scorer shuffles the rows and had not told the models which belong
together. Claude read the failed ideas the next morning and tested it.

## Who is who

| Job | Model | Where |
|---|---|---|
| Coder, reviewer, checker | Qwen4-35B-A3B, ISTA 3-bit, 4 chats at once | PC, RTX 4070 Ti SUPER 16 GB, port 8081 |
| Ideas | NemoChonk 95B-A7B, 3-bit, about 16 tokens/s; Qwen as a second voice | Laptop, RTX 3070 8 GB + 63 GB RAM, port 8086 |
| Library search | EmbeddingGemma 2 and Qwen3-Reranker-0.6B | Laptop, ports 8083 and 8085 |
| Scoring, bookkeeping, sandbox | Python, no model | PC, 16 cores |

The two machines talk over Tailscale. Start scripts: [servers/](servers). Measured speeds:
[SPEED.md](SPEED.md). To try another model as the coder, start it on port 8081 instead of Qwen
(`servers/pc/start_glimmer.sh` does this for Muse Glimmer 1.5 30B) and compare the evals.

## Step 10: the team improves a real method

```
 idea      NemoChonk (laptop) and Qwen write ideas, one change each. They see the best method
   |       so far and everything that was tried, with the scores.
 build     3 Qwen agents work side by side. Tools: run_python, read_file, score (3 looks), finish.
   |
 judge     plain code runs the new method on children it has not seen and counts the hits
   |
 keep      only if it wins again on fresh seeds, child by child, by more than 3 standard errors

 dice      the control: one more worker, without a model, tries random settings by the same rules
```

The dice answer the question that decides whether all this is worth it: **do the models find more
than chance?**

**The first night (Dec 21, 8 hours, still with the old scale):**

| | Ideas | Better on the search seeds | And again on fresh seeds, by more than 1 standard error | Kept |
|---|---|---|---|---|
| Models | 389 | 70 (18%) | 27 (6.9%) | 1 |
| Dice (with the afternoon before) | 320 | 26 (8%) | 16 (5.0%) | 1 |

- **77 ideas of the models never got a score:** the agents dropped 73 after their own tests, 4 crashed.
- **The models did not clearly beat the dice** (p = 0.3 for the small gains). Each side found one
  gain that was large enough to keep. Some of the 27 small gains are luck: 8 other ideas of the
  models came out worse by as much, but none of the dice. So both sides found real small gains in
  about 5 of 100 tries.
- **The kept idea** replaces every feature by normal scores. NemoChonk had it first, at 00:20, and was
  turned down with bad luck: five seeds are a coarse ruler. Qwen's version passed at 01:55. On 7 and
  12 new seeds both are 0.7 points better than before. On the 27 locked children the two kept
  gains (dice and models) together add 1.0 point (standard error 0.6).
- **The ideas went in circles.** Small changes to the matrix of votes came back about 90 times,
  "drop its diagonal" alone five times.
- **The best hint came from what could not be built.** About 35 ideas needed to know which recordings
  belong to the same child.

So three things changed after it: every child is compared with itself first; an idea that
was tried before in other words is not built again; and a promising idea gets up to 20 fresh seeds
instead of 5, which doubles the chance that a real gain of half a point is kept (26% to 52% in a
simulation). The writers now also see the code of the best method, not only its name.

A search that runs all night finds every hole in its scorer, so the holes are closed:

- The method never gets a label, and the folder it runs in has no data files.
- The rows are shuffled. In the data files they lie in task order: without this, the row number
  alone would score 100%.
- A recording must get the same group when it comes with fewer others, and the same input must
  give the same result.
- A file with a table of fitted numbers is refused.
- 27 children are never used in the search. `--final` tests the best method on them, and
  [every such look](results/locked_log.md) is written down, with the method it tested.

**Since Dec 22 it works in blocks by day.** Ctrl+C ends a block at any time: the ideas in work are
finished first, and the next block goes on with the same history, best method and waiting ideas.
Every idea is saved with the clock limit of the processor, because run times depend on it
([SPEED.md](SPEED.md#the-processor-clock-limit-time-and-heat)).

```bash
bash day.sh                                    # a block of 2 hours with expert roles, then save the evidence
bash day.sh tests                              # the two role tests of step 11, about 40 minutes
python step10_improve.py --ideas 2             # a short test with the models, about 15 minutes
python step10_improve.py --agents 0 --hours 1  # only the dice, needs no model
python step10_improve.py --final               # the honest number, use it rarely
```

## Step 11: who should have the ideas?

21 experts from five fields can take turns with a general writer: seven biologists, five
mathematicians, three physicists, three architects and three readers of literature
([prompts](prompts/README.md#the-expert-roles-in-experts), `python roles.py` lists them). Studies
found that an expert role does [not make answers more correct](https://arxiv.org/abs/2512.05858),
but that many different roles together with thinking step by step make ideas
[more different from each other](https://arxiv.org/abs/2602.20408). So the question is not which
expert is right, but whether experts find improvements that a general writer misses.

| Test | Question | Time |
|---|---|---|
| `step11_roles.py write` | Who has more really different ideas? And is the name of a role enough, or does its text matter? Nothing is built | about 15 minutes |
| `step11_roles.py rate --task movement` | Who can tell good ideas from bad ones, without seeing the results of the first night? And is that talent or luck? | about 15 minutes |
| `day.sh` | Whose ideas improve the method? | 300 ideas, about 6 hours in blocks by day. 600 if it is still open |

The general writer always plays along as the control, and the agent that builds an idea is not told
who had it. **The rules were fixed before the first block** ([roles.py](roles.py)):

- A hit is an idea that beats the best method and does it again on up to 20 fresh seeds by more than
  two standard errors. An idea without any effect passes in about 1 of 100 cases.
- The verdict comes after 300 built ideas, and after 600 if it is still open. If the experts are not
  ahead after 300, the test ends. No p-value is shown in between, because whoever looks after every
  block finds a difference sooner or later.
- Good ideas are rare, so only a large difference can be seen: if the general writer hits 4 times in
  100, the experts have to hit about 12 times to be noticed almost surely (90%).
  `python roles.py --plan` shows the whole table.

**Not run yet.**

## The other steps

| Program | What it does |
|---|---|
| `step5_agent.py --hypothesis "..."` | One claim, one agent: writes and runs scripts, gives a verdict, a reviewer checks it |
| `step6_ideas.py`, `step6_compare.py` | The first five expert roles propose claims about iris maps ([prompts/roles](prompts/roles)); compare which model brings new angles |
| `step5b_batch.py --modes nolib --jobs 4` | Tests a queue of ideas, 4 at a time |
| `step8_scout.py --match "..."` | Is this finding already known? Searches the paper library; quotes are checked by code |
| `step9_checker_test.py` | Can a model foresee results? (No.) |
| `tools/export_runs.py --write` | Copies the evidence of finished runs into `results/`, without private addresses |
| `tools/build_results_page.py` | Rebuilds the results page from the files in this repository |
| `step2_one_hypothesis.py`, `step7_lead_rag.py` | Earlier stages, kept because results refer to them |

Every script explains itself: `python <script> --help`.

## Tasks

| Task | Data | Lab module | Known answers |
|---|---|---|---|
| `movement_own` | The same data, every child compared with itself. Room is left in one feature set only (rqa: 80%, with labels 94%) | `movement_lab.py` | none yet |
| `movement` | 54 of the 81 children of the article, 5 feature sets | `movement_lab.py`. Same maps as my R code, seed by seed | `evals/movement_v1.json`, 12 claims |
| `som_iris` | 150 iris flowers | `som_lab.py`. Reproduces the benchmark run bit for bit; the training loop is compiled, 20 times faster with identical results | `evals/hypotheses_v2.json`, 24 claims (v1: 13) |
| `fractals` | Mandelbrot and Julia sets | `fractal_lab.py` | `evals/fractals_v1.json`, 13 claims |

A task is a folder in `tasks/`: `context.md` (what everybody knows), `findings.md` (what the team
found; hidden in evals, because it holds answers), `api.md`, `coder_notes.md` and `task.json`.

## Evals: is a change really better?

```bash
python evals/run_eval.py --set evals/hypotheses_v2.json --jobs 4 --tag qwen
python evals/compare.py results/evals/<first> results/evals/<second>     # item by item, with a sign test
python evals/run_reviewer_eval.py                                        # 8 planted mistakes
```

- **v1 (13 iris claims) and fractals (13) are used up.** Since Dec 18 every version gets 13 of 13.
- **v2 (24 iris claims): Qwen gets 22 right.** The set is built so that a quick look fails: with 5
  seeds about 4 of 20 claims come out wrong by bad luck alone, with 200 seeds fewer than 1. "Always
  rejected" scores 10 of 24.
- **movement_v1 (12 claims), answers computed on the 54 children: 11 right.** "Always supported"
  scores 5.
- **Two of the three wrong verdicts are "partly supported" for a claim that has only one part.** The
  third is a claim that the data cannot answer.
- **The reviewer has not earned its cost.** In these 36 runs and in the 120 runs of Dec 18 it changed
  no verdict, right or wrong, and used as many tokens as the coder. It did improve the wording of the
  evidence. `--no-review` leaves it out.

`python -m pytest` runs all tests without a GPU, against a fake model. GitHub Actions does the
same on every push.

## Setup

```bash
# once, on both machines
pip install -r requirements.txt
cp config.pc.example.json config.json        # laptop: config.laptop.example.json; fill in the addresses
python som_core.py                           # builds the fast loops (needs gcc) and checks them
sudo apt install bubblewrap                  # PC only: the sandbox
```

| | PC (Ubuntu) | Laptop (Windows) |
|---|---|---|
| Root folder | `~/LLMs/` | `D:\LLMs\` |
| This repository | `~/LLMs/local-llm-benchmark/` | `D:\LLMs\local-llm-benchmark\` |
| Start scripts and API key | `~/LLMs/servers/` | `D:\LLMs\servers\` |
| Archives, papers, indexes | `~/Kiwix`, `~/LLMs/papers` | `D:\LLMs\kiwix`, `D:\LLMs\indexes` |

Copy the start scripts from `servers/` into `LLMs/servers/`. The same key must be in both
`llm_key.txt` files. `config.json`, keys, archives, papers and `runs/` never go into git.

Without gcc (or with `SOM_CORE=off`) the labs use the slower NumPy loops with the same results.

## Safety

Scripts written by a model run in a **bubblewrap** sandbox on the PC: the system is read-only,
only the run folder can be written, `/home` is invisible (no keys, no personal files), there is no
network, memory is capped at 3 GB per process and scripts run at low priority. Check it with
`python sandbox.py ~/LLMs/servers/llm_key.txt`: no line may say "bad". Windows has no bubblewrap,
so agents run on the PC only.

## Folders

`tasks/` problems · `prompts/` versioned instructions and expert roles · `evals/` claims with known
answers · `experiments/` controlled experiments with reports · `results/` evidence in git · `runs/`
everything of every run, not in git · `rag/` [library search](rag/README.md) · `servers/` start
scripts · `tools/` helpers · `tests/`

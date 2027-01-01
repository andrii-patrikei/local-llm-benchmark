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
| **A map for raw recordings (pairs map)**, which learns its distance from pairs of recordings, without task names and without hand-picked features. Program and rule were in git before the test | 95.8% of the recordings of the 27 locked children are in the right group. A standard map on the same raw signals gets 60.2%, a method that sees the labels 98.1%. The published map on its best feature set gets 92.3%, with other splits of the children | [look 7](results/locked_log.md), [program](experiments/locked_pairs_map/run.py) |
| **A better way to read a trained map**: from the links between its nodes, and with ten small maps that vote | 86.6% and 88.1% with the old scale, 93.8% and 95.1% with the new one. Clustering without any map gets 94.0%, so the map is worth it as a picture, not for the accuracy | [movement_reading](experiments/movement_reading/report.md) |
| **The local models search for improvements**: 481 ideas in 12 hours, with 640 random settings as the control | They found the last 1.5 points: 94.7% became 96.2% on the 27 children set aside, a method that sees the labels gets 97.4%. About half of it is one idea, features that do not repeat each other (whitening). And the ideas that could not be built led to the first row | [whitening](experiments/whitening/report.md), [Step 10](#step-10-the-team-improves-a-real-method) |
| **The ideas are the bottleneck, not the building.** Haiku, Sonnet and Opus took the place of Qwen in the same loop | Opus: 5 real gains in 8 ideas, its method gets 97.5% on the 27 children set aside. Qwen: 2 in 90 and 96.1%. Haiku and Sonnet: 2 small ones in 40. But from the text alone small models, the local Qwen included, got about 70% of the gain of the first four ideas of Opus. Thinking before it writes does not help Qwen (1 real gain in 20 ideas), and Muse Glimmer 1.5 30B had none in 20 | [cloud_ideas](experiments/cloud_ideas/report.md) |
| **A forecast of forgetting** with nothing to tune: how much of its place does a class keep when it is no longer shown? | 359 settings, R² 0.993. 60 of them were forecast before they were run: R² 0.996 | [meanfield](experiments/meanfield/report.md) |
| **The team's own "no difference" findings were wrong**, 3 out of 3 | 30 to 40 random seeds were too few, 1,000 showed small but real effects | [findings_recheck](experiments/findings_recheck/report.md) |
| **Running code beats guessing** | Qwen guessed 9 of 13 known results, and got 13 of 13 by experiment. On 36 harder claims it got 33 right | [results/evals](results/evals) |
| **A second model is as good a coder as the first**: Muse Glimmer 1.5 30B (3 bits, completely on the graphics card) on the same 49 claims | 47 right, Qwen 46. It needs 1,830 instead of 4,990 tokens per claim, and 3.5% instead of 12% of its scripts crash. Both of its wrong answers are also wrong with Qwen | [exam](results/lora/exam.md) |
| **It also sees mistakes in plots**: 24 plots with one planted mistake and the same 24 without it | The code check (`check_figure`) finds 7, Muse 22, Qwen 18. Each model calls one good plot wrong. Muse and the code check together find 23. Qwen thinks four times as long, and six of its answers were cut off at the limit of 8,192 tokens | [eye test](results/evals/plots_v1_20261223-223837_Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/summary.md) |
| **And it is the better programmer**: a self-organizing map and the Mandelbrot set in Python, R, Julia and C++, three tries each, checked by plain code | Muse solved 24 of 24, Qwen 17. It needed 17 instead of 47 minutes and a quarter of the tokens. Not completely fair: six of Qwen's seven failures were stopped by the limit of 30 tool calls. A stricter look at the pictures afterwards gives 23 and 16 | [code exam](results/evals/code_v1_Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/summary.md) |
| **More room solved the hardest task, and a second model repaired more than the first one alone** (Dec 30): seven very hard programs in C++, three tries each. Muse on xhigh wrote them, then a new chat of Muse and Nano (NemoChonk 95B) each checked all 21 | Written: 16 of 21 right. After Muse 17, after Nano 19, no right program broken. All 5 misses had run out of context, none was secretly wrong. The task with 0 of 3 got 3 of 3 with one chat and 200,000 instead of 120,000 tokens. Small numbers: Nano is ahead by exactly the distance fixed before the run | [exam and rules](evals/seven_exam.py) |
| **Muse and Nano draw plots, no difference shown**: six pictures from the same data, plain code reads the finished figures | Nano 6 of 6 right, Muse 4. The rule fixed before asked for 3 more. One of Muse's mistakes is an axis that is one cell too long, which no eye sees | [drawing test](results/evals/draw_v1/summary.md) |
| **Fine-tuning made small models shorter, not better** (LoRA): Qwen3.5 2B and 4B learned from 256 checked solutions of Muse | About half the tokens. Right answers on the 49 claims: 2B 17 before and 17 after, 4B 44 before and 32 after. The loss had halved in both | [lora](lora/README.md#the-result-dec-28-2026), [exam](results/lora/exam.md) |
| **The reviewer is not worth its tokens** | On the 36 harder claims it corrected none of the 3 wrong verdicts and used as many tokens as the coder | same folder |
| **21 expert roles are not better than a general writer** in two quick tests | 75% against 71% new ideas that can be built, 62% against 61% in judging ideas (a coin flip gets 50%). But the experts look at more parts of the method | [Step 11](#step-11-who-should-have-the-ideas) |
| **No model could foresee results** | 11 and 9 of 36 ideas right, "always rejected" gets 23 | results page |

**Who did what.** The local models wrote the ideas and the tests of the iris findings, and the 481
ideas of the search. Whitening is their own idea, and they built it. Claude, a cloud model that is not
part of the running system, wrote much of the code with me, and proposed and ran the experiments on
reading the map and on forgetting. The first row of the table is shared: Qwen proposed nearly this step three times (ideas 523, 667 and 675, ranks
within the child), but the scorer shuffles the rows and had not told the models which belong
together. Claude read the failed ideas the next morning and tested it.

## Who is who

| Job | Model | Where |
|---|---|---|
| Builder and eyes of the new pipeline | Muse Glimmer 1.5 30B, ISTA 3-bit, 3 or 4 chats at once | PC, RTX 4070 Ti SUPER 16 GB, port 8081 |
| Coder, reviewer and checker of steps 5 to 11 | Qwen4-35B-A3B, ISTA 3-bit, 4 chats at once | the same, one of the two at a time |
| Reviewer for very hard programs | Nano (NemoChonk 95B-A7B), ISTA 2-bit, 3 chats at once, about 90 tokens/s together | PC, card + RAM, port 8081, instead of Muse. Or the laptop, one chat, 17 tokens/s |
| Ideas | NemoChonk 95B-A7B, 3-bit, about 16 tokens/s; Qwen as a second voice | Laptop, RTX 3070 8 GB + 63 GB RAM, port 8086 |
| Library search | EmbeddingGemma 2 and Qwen3-Reranker-0.6B | Laptop, ports 8083 and 8085 |
| Scoring, bookkeeping, sandbox | Python, no model | PC, 16 cores |

The two machines talk over Tailscale. Start scripts: [servers/](servers). Measured speeds:
[SPEED.md](SPEED.md). To try another model as the coder, start it on port 8081 instead of Qwen
(`servers/pc/start_glimmer.sh` does this for Muse Glimmer 1.5 30B) and compare the evals.

## The pipeline: two models and plain code

For tasks with numbers as the answer, where a mistake would hurt. No model decides alone that its own work is right.

```mermaid
flowchart TD
  T["Task: exact steps, a small example"] --> C["Coder: Muse, xhigh<br/>C++ and Python in two chats, 120,000 tokens each"]
  C --> F{"Finished?<br/>plain code"}
  F -- no --> S["Coder again: Muse alone<br/>one chat, 320,000 tokens"]
  S --> J
  F -- yes --> J{"Same numbers?<br/>plain code"}
  J -- "yes, everyday task" --> G["Green light"]
  J -- "no, or important" --> N["Reviewer: Nano, max<br/>checks and repairs"]
  N --> K{"Same numbers?<br/>plain code"}
  K -- yes --> G
  K -- no --> O["Open: a person looks"]
```

| Part | State |
|---|---|
| Two languages, comparison, a third program if they differ | written and used: [pair.py](pair.py). 12 of 12 questions about real data right, none wrong with a green light |
| Second try with more room | tested by hand with [room.sh](room.sh), not built in yet |
| Nano as the reviewer | tested in [seven_exam.py](evals/seven_exam.py), not built in yet |

The weak spot: a task that is easy to misread. Then two programs can agree on the same wrong number, which has happened. A small example in the task helps.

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

**Two blocks by day (Dec 22, together 2.5 hours, every child compared with itself):**

| | Built and scored | Kept | Gain on fresh seeds |
|---|---|---|---|
| Models | 90 (77 with a score) | 2 | Whitening +1.5 points, reading the links directly +0.1 |
| Dice | 320 | 1 | 20 maps instead of 10, larger and trained longer: +0.5 |

- **Whitening** turns and stretches the data until no feature says what another one already said. Qwen
  proposed it in the role "math and information". It is the largest single gain of all 1,121 tries.
- **Checked by hand outside the loop** ([report](experiments/whitening/report.md)): it helps the maps that
  vote, and only on the child's own scale. It makes the published map worse (-4.7 points) and spectral
  clustering too (-3.3). On the 27 children set aside whitening alone brings +0.8 points (95% interval
  +0.1 to +1.6), the whole program of the loop +1.5 (+0.6 to +2.4).

**Here the search on this data ends.** Where the points came from, on the 27 children set aside:

| Step | Right group | Found by |
|---|---|---|
| The published map | 72.1% | the article |
| Every child compared with itself | 91.6% | reading the ideas that could not be built |
| Ten small maps that vote | 94.7% | one experiment on how to read a map |
| 1,121 tries in 12 hours | 96.2% | the local models, and the dice a little |
| Instead of the last 90 ideas of Qwen: 8 ideas of Opus, same rules ([comparison](experiments/cloud_ideas/report.md)) | 97.5% | a cloud model |
| A simple method that sees the labels | 97.4% | for comparison |

Two good questions brought almost 23 points, the long search 1.5. With these features almost nothing is
left. For more it takes better features, made from the raw recordings.

**It works in blocks.** Ctrl+C ends a block at any time: the ideas in work are finished first, and the
next block goes on with the same history, best method and waiting ideas. Every idea is saved with the
clock limit of the processor, because run times depend on it
([SPEED.md](SPEED.md#the-processor-clock-limit-time-and-heat)).

```bash
bash day.sh                                    # a block of 2 hours with expert roles, then save the evidence
bash day.sh tests                              # the two role tests of step 11, about 30 minutes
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
| `step11_roles.py write` | Who has more really different ideas? And is the name of a role enough, or does its text matter? Nothing is built | 14 minutes |
| `step11_roles.py rate --task movement` | Who can tell good ideas from bad ones, without seeing the results of the first night? And is that talent or luck? | 14 minutes |
| `step11_roles.py sieve` | Can these guesses save work? | about 5 minutes, before the next block |
| `day.sh` | Whose ideas improve the method? | 300 ideas, about 6 hours in blocks by day. 600 if it is still open |

**The two quick tests (Dec 22, 28 minutes together)**

| | General writer | Experts, only the name | Experts, full role |
|---|---|---|---|
| Really different ideas | 59 of 82 (72%) | 66 of 82 (80%) | 65 of 80 (81%) |
| ... that can also be built | 58 (71%) | 58 (71%) | 60 (75%) |
| New ideas about one part only, how the groups are cut | 42% | 17% | 18% |
| Good and bad ideas put in the right order (a coin flip gets 50%) | 61% | not tested | 62% |

- **Experts look in more places** (p = 0.02 for the shares of all seven parts), but they do not have more usable ideas.
  The difference in the first row can be luck (p = 0.14), and 16 of 162 expert ideas needed something
  that the method never sees, such as the child of a recording. Of the general writer's 82 it was one.
- **The text of a role adds nothing** to its name.
- **Nobody is an expert in judging.** The best expert gets 70%, the best of 21 identical general writers 71%.
- **But bad ideas are easy to spot.** The third with the worst guesses of all 42 raters held none of the
  8 small gains and 16 of the 20 ideas that failed. So there is a [sieve](sieve.py): five raters look at twelve ideas, and
  the worst third is not built, except one of four as a control. It may only be used after a check on
  267 other ideas of the first night. The search ended before that, so nobody knows yet if it works.

[All ideas and guesses](results/roles)

**The long test: whose ideas improve the method?** The general writer always plays along as the control,
and the agent that builds an idea is not told who had it. The rules were fixed before the first block
([roles.py](roles.py)):

- A hit is an idea that beats the best method and does it again on up to 20 fresh seeds by more than
  two standard errors. An idea without any effect passes in about 1 of 100 cases.
- The verdict comes after 300 built ideas, and after 600 if it is still open. If the experts are not
  ahead after 300, the test ends. No p-value is shown in between, because whoever looks after every
  block finds a difference sooner or later.
- Good ideas are rare, so only a large difference can be seen: if the general writer hits 4 times in
  100, the experts have to hit about 12 times to be noticed almost surely (90%).
  `python roles.py --plan` shows the whole table.

**Stopped after 90 of 300 ideas, without a verdict**, because the search itself ended
([table](results/improve_own/experts.md)). The experts had 2 hits in 67 built ideas, the general writer
none in 23. That says nothing: with equal luck both hits would fall on the experts in more than half of
all cases. An answer takes another problem with more room.

## A small model learns from a big one

Can a small model learn to check claims like a big one? Muse solved 285 new claims about other data, plain
code kept 256 good solutions, and Qwen3.5 2B and 4B learned from them (LoRA). Both took the same exam
before and after: 49 claims that they never saw in the training. The answer is no: they write about half as
much, but the 2B is not better (17 and 17 right) and the 4B is worse (44 and 32). The numbers, the likely
reason and every command: [lora/](lora/README.md)

## The PC on the phone

`bash pair.sh examples/precision.md` solves a task in two languages, in two chats, and plain code compares the numbers. If they differ, a third program
decides, then Muse checks, or writes a new program if one was too slow. A list keeps every case in which two languages disagreed ([pair.py](pair.py)).

`bash phone.sh` makes a page for the phone: type a prompt, pick a model, and the PC builds the program, runs it in the sandbox, runs it
again from zero and shows pictures, numbers and code. The evals have buttons too. Another model is one entry in a list, and only the
owner of the PC gets in, over Tailscale. How to start it: [phone/](phone/README.md)

## The other steps

| Program | What it does |
|---|---|
| `step5_agent.py --hypothesis "..."` | One claim, one agent: writes and runs scripts, gives a verdict, a reviewer checks it |
| `step6_ideas.py`, `step6_compare.py` | The first five expert roles propose claims about iris maps ([prompts/roles](prompts/roles)); compare which model brings new angles |
| `step5b_batch.py --modes nolib --jobs 4` | Tests a queue of ideas, 4 at a time |
| `step8_scout.py --match "..."` | Is this finding already known? Searches the paper library; quotes are checked by code |
| `step9_checker_test.py` | Can a model foresee results? (No.) |
| `tools/export_runs.py --write` | Copies the evidence of finished runs into `results/`, without private addresses |
| `tools/movement_raw.py physical_exercise.csv` | Cuts the raw signals of the 54 children for development out of the published file, for [examples/pairs_map.md](examples/pairs_map.md) |
| `tools/build_results_page.py` | Rebuilds the results page from the files in this repository |
| `step2_one_hypothesis.py`, `step7_lead_rag.py` | Earlier stages, kept because results refer to them |

Every script explains itself: `python <script> --help`.

## Tasks

| Task | Data | Lab module | Known answers |
|---|---|---|---|
| `movement_own` | The same data, every child compared with itself. The search ended here on Dec 22 | `movement_lab.py` | none |
| `movement` | 54 of the 81 children of the article, 5 feature sets | `movement_lab.py`. Same maps as my R code, seed by seed | `evals/movement_v1.json`, 12 claims |
| `som_iris` | 150 iris flowers | `som_lab.py`. Reproduces the benchmark run bit for bit; the training loop is compiled, 20 times faster with identical results | `evals/hypotheses_v2.json`, 24 claims (v1: 13) |
| `fractals` | Mandelbrot and Julia sets | `fractal_lab.py` | `evals/fractals_v1.json`, 13 claims |
| `som_wine`, `som_cells`, `som_digits` | Wines, tumour cells, handwritten digits. Only for the training of a small model | [lora/labs/](lora/labs) | [lora/claims/](lora/claims), 285 claims |

A task is a folder in `tasks/`: `context.md` (what everybody knows), `findings.md` (what the team
found; hidden in evals, because it holds answers), `api.md`, `coder_notes.md` and `task.json`.

## Evals: is a change really better?

```bash
python evals/run_eval.py --set evals/hypotheses_v2.json --jobs 4 --tag qwen
python evals/compare.py results/evals/<first> results/evals/<second>     # item by item, with a sign test
python evals/run_reviewer_eval.py                                        # 8 planted mistakes
python evals/plot_exam.py                                                # the eye test: 24 plots with a planted mistake, 24 without (EYES=ram servers/pc/start_glimmer.sh)
bash exam.sh real                                                        # the real test: six questions about the movement data and maps, answered by the two-language pipeline
bash exam.sh lines                                                       # is Qwen worth a place behind two looks of Muse? With the 15 wrong hard programs
bash exam.sh libs check                                                  # do Stack Overflow, Wikipedia and the manuals answer, and how fast? No model needed
bash exam.sh libs easy                                                   # Muse writes the 24 easy programs without and with these libraries. libs hard: the same with the hard ones
EXAM=evals/help_exam.py bash exam.sh muse                                # all four ways with the hard tasks: a longer text, the library, both, and neither
bash exam.sh check                                                       # the code exam: do all four languages work in the sandbox, are the right programs accepted?
bash exam.sh both                                                        # Muse, then Qwen: a map and the Mandelbrot set in Python, R, Julia and C++, three tries each
bash exam.sh review                                                      # the review exam: both check 57 programs, 24 of them with a hidden mistake
bash exam.sh hard                                                        # the hard exam: Muse writes 32 hard programs, both check them. What does a second look bring?
```

- **The code exam** repeats the first tests of this repository without a human in the loop. The model gets a folder,
  a shell and eyes ([builder.py](builder.py)). Then plain code runs each program again in an empty folder and compares
  every number with the right answer. The start of the map and the order of the flowers are given, so all four
  languages have to find the same map, to the sixth digit. It also counts time, tokens, and the speed and memory of the programs.
- **The review exam** asks if a second look is worth it when a bug is well hidden. The programs come from the code exam:
  24 right ones, the same 24 with one mistake that does not stop the program ([hidden_mistakes.py](evals/hidden_mistakes.py)),
  and 9 that really were wrong. Each model checks its own programs and those of the other one, and may repair them.
- **The hard exam: Muse writes 26 of 32 hard programs right** (deep zoom, Buddhabrot, 55,641 islands, recurrence, a map with DTW
  distance, all in C++ and Julia, 50 minutes). Of the 6 wrong ones 4 were stopped by the limit of 40 tool calls, only 2 were finished
  and had a hidden mistake. A second look by Muse itself repaired 3 of 6 and broke none. But 2 of these 3 were simply unfinished work.
  It missed a sum that was only half: its own program for comparison was too slow, so it left that number out and said "right".
  Plain code sees all 6 without a model: 4 were stopped by the limit, and the other 2 differ from the three programs that agree
  ([summary](results/evals/hard_v1_Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS/summary.md)). Qwen has checked 17 of 32 so far:
  one of its answers was cut off in the middle of a file, and that ended the exam. This is repaired, the rest follows.
- **The real test (not run yet)** asks six questions as a person would write them, about the movement data of the article, maps, and one claim
  from a search for a better map. The whole two-language pipeline answers, also the part where Muse names the numbers. Plain code then
  counts how often it is right, how often it honestly says "open", and how often it stands behind a wrong number ([real_exam.py](evals/real_exam.py)).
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
- **The help exam (only a trial so far)** asks what the builder is missing: the long instructions of the first tests, the offline
  Wikipedia, Stack Overflow and manuals, or nothing. The rule was fixed before the first run ([help_exam.py](evals/help_exam.py)).
  In a trial with four easy programs Muse was allowed to search and never did. So now two searches come before the first file. First only
  the libraries are compared: with the easy tasks of the code exam, then with the hard ones.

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
answers · `experiments/` controlled experiments with reports · `lora/` [training of a small
model](lora/README.md) · `phone/` [the PC on the phone](phone/README.md) · `results/` evidence in git · `runs/` everything of every run, not in git ·
`rag/` [library search](rag/README.md) · `servers/` start scripts · `tools/` helpers · `tests/`

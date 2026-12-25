# The hard exam: what does a second look really bring?

Eight hard tasks in C++ and Julia, written by Muse, checked by plain code. How it works: [hard_exam.py](../../../evals/hard_exam.py)

Model files: Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS. The build of the engine is in tries.jsonl and reviews.jsonl.

| | Right before | after Muse has checked | after Qwen4 has checked |
|---|---|---|---|
| **Right programs** | **26 of 32** | **29 of 32** | **28 of 32** |
| C++ | 12 of 16 | 13 of 16 | 13 of 16 |
| Julia | 14 of 16 | 16 of 16 | 15 of 16 |
| Deep zoom | 3 of 4 | 4 of 4 | 3 of 4 |
| Buddhabrot | 4 of 4 | 4 of 4 | 4 of 4 |
| Islands | 3 of 4 | 3 of 4 | 4 of 4 |
| Centres | 1 of 4 | 2 of 4 | 1 of 4 |
| Road into chaos | 3 of 4 | 4 of 4 | 4 of 4 |
| Recurrence | 4 of 4 | 4 of 4 | 4 of 4 |
| Map of movements | 4 of 4 | 4 of 4 | 4 of 4 |
| Hexagonal map | 4 of 4 | 4 of 4 | 4 of 4 |

| The checks | Muse | Qwen4 |
|---|---|---|
| **Wrong programs repaired** | 3 of 6 | 2 of 6 |
| Wrong programs called wrong | 5 of 6 | 6 of 6 |
| **Right programs broken** | 0 of 26 | 0 of 26 |
| Right programs called wrong | 0 of 26 | 0 of 26 |
| Minutes for one check (middle of all) | 1.4 | 6.4 |
| Minutes for all, several at the same time | 29 | 94 |
| Tokens for one check (middle of all) | 3,028 | 25,582 |
| Stopped by the limit of tool calls or tokens | 2 | 5 |

Muse needed 3.2 minutes and 9,065 tokens for one program (middle of all), 50 minutes for all of them. 5 were stopped by the limit of tool calls or tokens.

Without any check: if plain code only compares the programs of a task and takes the result that most of them have, it gets the right one in 7 of 8 tasks, a wrong one in 0, and none in 1.

What was wrong, and who has repaired it:

- deepzoom_cpp_1: counts: 90.5 % of the counts are wrong; numbers: ValueError: zero-size array to reduction operation minimum which has no identity **Muse: repaired, Qwen4: still wrong**
- islands_cpp_1: numbers: total is 1247598901, right is 2495175758 **Muse: still wrong, Qwen4: repaired**
- centres_cpp_1: runs: there is no centres.cpp **Muse: still wrong, Qwen4: still wrong**
- doubling_julia_1: steps: delta(10) is off by 9e-09 **Muse: repaired, Qwen4: repaired**
- centres_cpp_2: list: 2010 of 2010 centres are missing; numbers: centres is 0, right is 2010; real is 0, right is 170 **Muse: still wrong, Qwen4: still wrong**
- centres_julia_2: runs: there is no centres.jl **Muse: repaired, Qwen4: still wrong**

Rule fixed before the first run: with fewer than 5 wrong programs of 32 the exam was too easy. A check is worth its time if it turns at least a quarter of the wrong programs into right ones, minus the programs that it breaks. If both models do that, Muse checks, unless Qwen brings at least 3 programs more. If no model does it, the pipeline goes without a check.

**Muse repaired 3 of 6 and broke 0: worth its time.**

**Qwen4 repaired 2 of 6 and broke 0: worth its time.**

**Muse checks.**

One picture for every task, drawn by plain code from the first right program:

![Eight pictures](gallery.jpg)

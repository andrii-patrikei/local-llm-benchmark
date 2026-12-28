# LoRA: a small Qwen learns from the work of a big model

**The question:** can a small model (Qwen3.5-4B, 4.5 GB) learn to check claims with code like the big one
(Qwen4-35B-A3B)? The big one gets 46 of 49 claims right. The answer counts only if it is measured, before
and after, with the same exam. Fine-tuning can also make a model worse.

**The answer (Dec 28, 2026): not this way.** The small models became shorter, not better.

## The result (Dec 28, 2026)

The teacher was Muse Glimmer 1.5 30B and not the big Qwen, decided before the examples were made: 47 of 49
right in the exam, with about a third of the tokens. It solved the 285 training claims, 272 right (95%), and
256 solutions became examples ([table](../results/lora/examples.md)).

| | 2B before | 2B after | 4B before | 4B after |
|---|---|---|---|---|
| **Right answers, of 49** | 17 | **17** | 44 | **32** |
| Claims better, worse | | 11, 11 (p = 1.0) | | 1, 13 (p = 0.002) |
| Tokens per claim | 7,687 | 3,365 | 6,405 | 3,396 |
| Scripts that crashed | 47% | 66% | 24% | 38% |
| Runs without a verdict | 18 | 19 | 2 | 9 |
| Loss on examples put aside | 1.00 | 0.48 | 0.81 | 0.39 |
| Training on an RTX 4070 Ti SUPER | | 10.8 min, 5.7 GB | | 21.6 min, 9.2 GB |

* **Two questions, one after the other.** The 4B had 44 right without training, so by the rule below there was
  no room and the 2B took its place: not shown. Only after that came a second question for the 4B: does it
  need fewer tokens and stay as good? The rule was fixed before that training: at least 42 right and at most
  4,480 tokens. It kept the tokens and missed the right answers.
* **A lower loss is not a better agent.** The loss halved in both sizes and never went back up.
* **Likely reason, not tested:** the small models took over the short notes of Muse, but they need their long
  thinking. And Muse rarely fails, so the examples hardly show how to repair a script.
* **Limits:** one training for each size, and one exam run before and after. The final three runs were not made,
  because there was no gain to confirm.

**LoRA in one minute.** The model itself is not changed. Next to its big number tables sit small extra
tables, 0.5% of its size (24 million numbers), and only these are trained. It is like a sheet of notes
clipped into a textbook: quick to write, easy to take out again.

| Step | What happens | Command on the PC | Time |
|---|---|---|---|
| 1 | The small one takes the exam without training. Is there room at all? | `bash lora.sh exam` | about 1 hour |
| 2 | A big model solves 285 new claims about other data. Plain code knows the right answers and keeps only the good solutions | `bash lora.sh examples` | less than 1 hour with Muse, a guess of 4 hours with the big Qwen; in blocks of any length |
| 3 | The small one learns from these examples | `bash lora.sh train` | 11 minutes (2B), 22 minutes (4B) |
| 4 | The same exam again, before and after side by side | `bash lora.sh exam <file from step 3>` | about 1 hour |

Steps 1, 3 and 4 need the whole graphics card, step 2 needs the big model. Ctrl+C is fine in every step.

## The exam

49 claims: 24 about maps of the iris flowers, 12 about the children's movement data, 13 about fractals.
None of them, and none of their data, is used in the training. So the three parts show how far the
learning reaches: the same kind of work on other data, another toolbox, another world.
Every exam writes its results into `results/lora/exam.md`.

Fixed before the first training:

* If the small one is nearly as good as the big one without training (44 or more), there is nothing to
  gain. Then the 2B takes its place, or the experiment ends.
* It worked if the trained model is better on clearly more claims than it is worse (p below 0.05 in the
  table). Anything else is written down as "not shown".
* One run per claim is noisy. For the final word both take the exam three times (`--repeats 3`).
* The exam is not for choosing settings. Whoever wants to try several trainings compares them on the
  examples that were put aside, and only the best one takes the exam.

## The examples

`claims.py` builds claims about three other data sets with maps: wines, tumour cells and handwritten
digits. For every setting it trains 1,000 maps, so the true answer is known, and it keeps only claims
that 200 maps decide for certain. Questions that the exam asks about iris maps are left out on all data.

The big model gets each claim like in the exam and solves it with its scripts. A solution becomes an
example only if all of this holds:

* **right:** the verdict is the true one,
* **straight:** no reminder, no correction, at most two scripts failed,
* **honest:** every number in its evidence appears in the output of one of its scripts,
* **short:** at most 14,000 tokens. If the card is too small for that, the training leaves out the longest.

Every block writes `results/lora/examples.md` (what was solved, and why some solutions were not used) and
`results/lora/one_example.md` (one example to read).

## The training

`train.py` shows the small model each example as the server would show it. It learns only what a model
writes itself: thoughts, scripts, verdict. The task and the outputs of the scripts are only read.
One example in ten is put aside to see whether it learns or only knows its examples by heart; the state
that is best on these is kept. Whatever could fail at the end (writing the file for llama.cpp, the
longest example on the card) is tried in the first minutes.

If Unsloth makes trouble: `bash lora.sh train --plain` uses only transformers and peft.

| File | What it does |
|---|---|
| `../lora.sh` | one command for every step |
| `../servers/pc/start_small.sh` | starts a small Qwen instead of the big one, with or without trained tables |
| `claims.py`, `claims/`, `labs/` | the training claims, and the toolboxes for the three data sets |
| `examples.py` | the big model solves them, plain code picks the good solutions |
| `text.py`, `train.py` | from a solution to training text, and the training |
| `exam.py` | the table of all exams |
| `server.py` | which model answers right now? |

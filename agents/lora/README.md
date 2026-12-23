# LoRA: a small Qwen learns from the work of the big one

**The question:** can a small model (Qwen3.5-4B, 4.5 GB) learn to check claims with code like the big one
(Qwen4-35B-A3B)? The big one gets 46 of 49 claims right. The answer counts only if it is measured, before
and after, with the same exam. Fine-tuning can also make a model worse.

**LoRA in one minute.** The model itself is not changed. Next to its big number tables sit small extra
tables, 0.5% of its size (24 million numbers), and only these are trained. It is like a sheet of notes
clipped into a textbook: quick to write, easy to take out again.

| Step | What happens | Command on the PC | Time |
|---|---|---|---|
| 1 | The small one takes the exam without training. Is there room at all? | `bash lora.sh exam` | about 1 hour |
| 2 | The big one solves 285 new claims about other data. Plain code knows the right answers and keeps only the good solutions | `bash lora.sh examples` | about 4 hours, in blocks of any length |
| 3 | The small one learns from these examples | `bash lora.sh train` | 1 to 3 hours |
| 4 | The same exam again, before and after side by side | `bash lora.sh exam <file from step 3>` | about 1 hour |

Steps 1, 3 and 4 need the whole graphics card, step 2 needs the big Qwen. Ctrl+C is fine in every step.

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

The big Qwen gets each claim like in the exam and solves it with its scripts. A solution becomes an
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
| `examples.py` | the big Qwen solves them, plain code picks the good solutions |
| `text.py`, `train.py` | from a solution to training text, and the training |
| `exam.py` | the table of all exams |
| `server.py` | which model answers right now? |

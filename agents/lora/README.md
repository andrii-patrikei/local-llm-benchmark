# LoRA: a small Qwen learns from the work of the big one

**The question:** can a small model (Qwen3.5-4B, 4.5 GB) learn to check claims with code like the big one
(Qwen4-35B-A3B)? The big one gets 46 of 49 claims right. The answer counts only if it is measured, before
and after, with the same exam. Fine-tuning can also make a model worse.

**LoRA in one minute.** The model itself is not changed. Next to its big number tables sit small extra
tables, about 1% of its size, and only these are trained. It is like a sheet of notes clipped into a
textbook: quick to write, easy to take out again.

| Step | What happens | Command on the PC | Time |
|---|---|---|---|
| 1 | The small one takes the exam without training. Is there room at all? | `bash lora.sh exam` | about 1 hour |
| 2 | The big one solves new claims about other data (wines, tumour cells, digits). Plain code knows the right answers and keeps only the good examples | later | 2 to 3 hours |
| 3 | The small one learns from these examples | later | 1 to 3 hours |
| 4 | The same exam again, before and after side by side | `bash lora.sh exam <file>` | about 1 hour |

**The exam** has 49 claims: 24 about maps of the iris flowers, 12 about the children's movement data, 13
about fractals. None of them, and none of their data, is used in the training. So the three parts show
how far the learning reaches: same kind of work on other data, another toolbox, another world.
Results: [results/lora/exam.md](../results/lora/exam.md)

| File | What it does |
|---|---|
| `../lora.sh` | one command for every step |
| `../servers/pc/start_small.sh` | starts a small Qwen instead of the big one |
| `exam.py` | the table of all exams |
| `server.py` | which model answers right now? |

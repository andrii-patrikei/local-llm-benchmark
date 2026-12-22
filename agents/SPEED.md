# Speed: what the PC can do

[Back to the agents](README.md)

Measured on Dec 18, 2026 with `evals/bench_server.py`.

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

The cost starts right away: 15% more context (300K) already costs 20 to 35% of the speed. At
262K the server keeps a 4.5 GB cache of often used MoE experts on the GPU (`moe cache auto:
... cache budget 4559 MiB`). A bigger context takes GPU memory from that cache first, so more
words need the slow path through system RAM. At 524K the cache is gone and whole layers move
off the GPU. The agents never need it (peak about 25K tokens per run), so 262K is the right
size for a 16 GB GPU.

Memory note: with mmap, the expert weights show up as file cache (`free -h`: 9 GB used,
20 GB cache, 19 GB "available"), not as used memory. Under memory pressure Linux can drop
those pages and the server would re-read them from disk; `--load-mode none` (suggested in
the server log) keeps them in normal memory. Not tested yet.

## The lab itself (Dec 21)

The models were not the slow part: one 8x5 map took 54 ms in NumPy, so 1,000 seeds took a
minute and the agents settled for 5 to 40. `som_core.c` does the same steps with **the same
result to the last bit** in about 2.5 ms (measured on a small cloud machine, one thread), and
`train_many` uses several threads. `python som_core.py` checks both on your machine. What more
seeds changed: [experiments/findings_recheck/report.md](experiments/findings_recheck/report.md).

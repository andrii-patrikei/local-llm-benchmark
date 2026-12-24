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

**Drafting with MTP helps one chat and slows down four (Dec 23).** MTP guesses two tokens ahead, and the
model checks them in the same step. `bench_server.py --context 2000 --max-tokens 1500`, clock limit
4.6 GHz, one run each. Tokens per second, all chats together (one chat while it writes):

| Chats | With MTP | Without |
|---|---|---|
| 1 | **140** (165) | 113 (127) |
| 2 | 177 (107) | 183 (103) |
| 4 | 220 (68) | **263** (76), 20% more |

- Without MTP a step takes 7.9 ms with one chat, 9.7 with two and 13.1 with four, so every further token
  in a step costs about 1.8 ms. For one chat two guesses make a step 45% longer and bring about twice the
  tokens (if two of three guesses are right). For four chats eight guesses make it twice as long, also for
  about twice the tokens: nothing is won. This is an estimate from the table, not a measurement.
- MTP also needs memory. Without it 6.4 GB of the experts stay on the card, with it 4.6 GB (Dec 18).
- So `MTP=off ./start_qwen.sh` for the agents, and MTP on for one chat.
- The test writes normal text. Code is easier to guess, so the difference may be smaller there. Not measured.
- These numbers cannot be compared with the table above (1,500 instead of 400 tokens, and a clock limit).

**Muse Glimmer 1.5 30B (Dec 23),** completely on the card, 131K shared context, DFlash2 drafts of up to 15 tokens. The same test:

| Chats | Muse | Qwen, the better of the two settings |
|---|---|---|
| 1 | 82 (87) | 140 (165) |
| 2 | 118 (66) | 183 (103) |
| 4 | 161 (52) | 263 (76) |

- Muse writes more slowly, but it needs fewer tokens: 1,830 instead of 4,990 per claim. The 20 ideas of
  [idea_race.py](experiments/idea_race.py) took it 16 minutes, Qwen 34.
- The test writes normal text, where few of its drafts are right. With code the server log showed 110 to 160 t/s
  for one chat. Shorter drafts could help with four chats. Not tested.
- It uses 14.0 of the 16.4 GB of the card.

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
`train_many` uses several threads. `python som_core.py` checks both on your machine. For the robust maps of the
movement data there is a second version for processors with AVX-512, again with the same bits: 16 instead of 47 ms per
map on the cloud machine, so one look of the scorer takes 15 instead of 39 seconds there. What more
seeds changed: [experiments/findings_recheck/report.md](experiments/findings_recheck/report.md).

## The processor: clock limit, time and heat

At full speed the Ryzen 9 9950X reached 96 °C, one degree more than it should. So it runs with a
clock limit, and that limit is part of every time measured here. Since Dec 22 every result saves it
(`clock_limit_ghz` in `history.jsonl` and `verdict.json`), and every run of step 10 also notes the
real clock and the temperature in its `summary.md`.

**The clock test (Dec 22).** The same fixed job, 16 processes, no graphics card, 4 minutes per limit
([results/bench](results/bench)):

| Limit | Speed | Temperature, mean (highest) | Power | Energy for one round |
|---|---|---|---|---|
| 4.2 GHz | 1.00 | 63 °C (64) | 135 W | 1.50 kJ |
| **4.6 GHz** | **1.09** | **76 °C (77)** | **172 W** | **1.75 kJ** |
| 4.8 GHz | 1.12 | 82 °C (84) | 189 W | 1.88 kJ |
| 5.0 GHz | 1.12 | 84 °C (87) | 191 W | 1.89 kJ |

- **Power is the limit, not heat.** At about 190 W the processor does not get faster any more (the
  socket limit of this model is 200 W). Judged by its speed it then runs at about 4.7 GHz, whatever
  the limit says.
- **4.6 GHz is the setting for long runs:** 97% of the top speed, 9 °C cooler than 5.0, and room for the
  heat of the graphics card.
- All rounds at all limits gave the same groups to the last bit, so the processor makes no mistakes.
- The column "Real clock" in the file of this first test is too rough. 4.41 GHz at the 4.8 limit cannot
  be right, because that run was faster than the one at 4.6. The script now counts only the threads
  that work.

| When | Limit |
|---|---|
| Until the evening of Dec 21 | none |
| The night of Dec 21 to 22 | 4.2 GHz, set shortly after the start |
| Blocks by day since Dec 22 | 4.6 GHz. With the graphics card working: 73 to 79 °C on average, 89 °C at most |

```bash
python machine.py               # limit, real clock and temperature now
python machine.py --limit 4.6   # set the limit, a restart removes it
python evals/bench_clock.py     # the clock test, about 16 minutes
```

What it brings: in the night one idea took 3.7 minutes, and roughly half of that was processor work
(scripts and scores), the rest was Qwen on the graphics card. So 4.6 instead of 4.2 GHz should give
about 4% more ideas per hour, and up to 9% more settings of the dice. This is an estimate.

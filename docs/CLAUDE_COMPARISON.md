# Local Qwen vs Claude models

Two tasks, identical prompts and instructions: **(A) high-precision arithmetic in C++** and **(B) a Self-Organizing Map in Python**.

# Part A: high-precision C++ task

[Back to README](../README.md)

> **Self-evaluation notice.** The Claude runs were scored by Claude (Opus 5.5), the same model family as three of the runs. To limit bias, scores lean on objective checks: exact answers, every error value compared against an independent run, the hidden precision trap, hover data and axis checks, and speed re-timed by me on an idle machine. Plots were reviewed by me and by the repo owner.

## Setup

| | Qwen4-35B-A3B (local) | Claude runs |
|---|---|---|
| Prompt | C++ MPFR prompt from [PROMPTS.md](PROMPTS.md), including my wrong "about 50 / 125 / 250" guess | Identical |
| Instructions | v2 (the Qwen C++ run predates v3) | v3 ([INSTRUCTIONS.md](INSTRUCTIONS.md)), with notes that `zim_query` is unavailable |
| Environment | Unsloth Studio sandbox, 9950X, offline docs via MCP | Claude agent harness: shell, file tools, web access; 2-core cloud VM; all 5 runs at the same time |
| Isolation | n/a | Each run had its own folder and no access to this repo or other runs. Opus max tried to look under `/root` for a headless browser; that was blocked and it did not retry |
| Effort | Extra High | Opus 5.5: low, high, max. Sonnet 5.5 and Haiku 5.5: default |

## Results

| Run | First bad step (53 / 128 / 256) | Matches R and gmpy2 exactly | Avoided the `1 − x` trap | Hover data per point | Log axis correct | Legend outside | Tokens | Tool calls | Wall time | **Score** |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen (local), v2 | 36 / 115 / 242 | 53-bit only | ✗ | ✓ | ✓ | ✗ (overlaps a curve) | 116K | n/a | n/a | **9** |
| **Qwen (local), v5 + llm_tools** | 36 / 115 / 241 | ✓ | ✓ | ✓ | ✓ | ✓ | **54K** | n/a | ~5 min | **9.5** |
| Haiku 5.5 | 36 / 115 / 241 | ✓ | ✓ | ✓ | ✓ | ✓ | 89K | 14 | 3.2 min | **9** |
| Sonnet 5.5 | 36 / 115 / 241 | ✓ | ✓ | ✓ | ✓ | ✗ (inside, said so) | 71K | 10 | 1.5 min | **8.5** |
| Opus 5.5 low | 36 / 115 / 241 | ✓ | ✓ | ✓ | ✓ | ✓ | 66K | 7 | 1.3 min | **8.5** |
| Opus 5.5 high | 36 / 115 / 241 | ✓ | ✓ | ✓ | ✓ | ✓ | 90K | 20 | 4.8 min | **9.5** |
| Opus 5.5 max | 36 / 115 / 241 | ✓ | ✓ | ✓ | ✓ | ✓ | 194K | 53 | 18.8 min | **10** |

"Matches exactly" = every one of the 1,200 error values equals the R run (which agrees with an independent gmpy2 recomputation) to 3 decimals in log10. Token counts are not strictly comparable: Qwen's figure is its chat context in Unsloth; Claude's is the agent's total usage.

### Speed, re-timed one program at a time on the same idle machine (ns per step)

| Program | double | 128 bits | 256 bits |
|---|---|---|---|
| Qwen (local) | 3.97 | 99.3 | 120.1 |
| Opus low | 3.97 | 87.6 | 96.6 |
| Opus high | 2.48 | 84.7 | 95.9 |
| Opus max | 2.47 | 81.6 | 96.1 |
| Sonnet | 2.52 | 86.6 | 99.7 |
| Haiku | 3.02 | 82.9 | 95.8 |

- MPFR speed is close for all Claude programs (82 to 100 ns). Qwen's is 15 to 25% slower, likely because it multiplies by 4 with a full `mpfr_mul` against a stored constant, while the Claude programs use `mpfr_mul_2ui` or `mpfr_mul_ui` (an exponent shift or small-integer multiply).
- Double speed (2.5 to 4 ns) depends on how the expression is written and compiled, not on the machine.

## What each run did beyond the task

| Run | Notable checks and analysis | Weak points |
|---|---|---|
| Qwen (local) | Corrected the prompt's expected values; independent check of the reference with Python `decimal` | `1 − x` kept at 2048 bits in the accuracy runs (256-bit answer 242 instead of 241); legend overlaps a curve |
| Haiku | Best of 3 timing; volatile sink; tested print formats with small C programs; cited header line numbers | No independent reference check; did not save REPORT.md (blocked by the harness) |
| Sonnet | 3072-bit run to verify the reference; correct explanation via the Lyapunov exponent | Legend inside the plot (admitted); skipped the N = 1e6 probe; no simple reference version (argued it was unnecessary) |
| Opus low | Fastest and cheapest; clear report | Explanation of the gap is loose (assumed start error 2^−p, predicts 33 / 108 / 236); single timing run; minimal checks (x(1), x(2) by hand) |
| Opus high | 4096-bit reference check; **MPFR at 53 bits bit-identical to double at all steps**; predicted 36.8 / 113.1 / 241.2 from measured start error and growth; best plot (threshold line, first bad step in legend) | Did not open the HTML in a browser (none did) |
| Opus max | Everything above, plus: **closed form x(n) = sin²(2ⁿ·asin√0.1) at 4096 bits** matching every line of reference.csv; exact rational check of early steps; fast loop bit-identical to the simple loop; tested CSV append behaviour; found and fixed a bug in its own check; explained the 128 vs 256 cost via MPFR 4's sub-128-bit fast path (with source) | 2× the tokens of Opus high and ~4× the time for a task Opus high already solved well |

<p align="center">
  <img src="../images/precision_cpp_opus_max.png" width="480" alt="Opus max precision plot"><br>
  <em>Opus 5.5 max: threshold line, labelled crossings, values on bars, legend outside.</em>
</p>

### Retest: Qwen C++ precision with v5 (hints removed)

Same prompt (including my wrong "about 50/125/250" guess), fresh chat, High effort, Unsloth Studio v0.1.933. For this run I **removed the two v5 lines that would give the answer away** ("every variable in a p-bit run uses p bits" and "use `mpfr_mul_ui`/`mpfr_mul_2ui`").

- **Avoided the trap unaided:** its scratch value `1 − x` is allocated at the run's precision. 256 bits gives **241**; all 1,200 error values match the R run exactly.
- **Faster code:** multiplies by 4 with `mpfr_mul_ui`. Re-timed on my machine in the same session as Opus high: 70.6 / 77.0 ns per step vs Opus high's 70.6 / 77.8. The earlier 15 to 25% speed gap is gone.
- **Verification:** reference re-computed in Python `decimal` at 900 digits (0 mismatches), md5 reruns, best of 3 timing, `check_figure` and `check_plotly` OK.
- **Tokens:** 54K, down from 116K for the first C++ run.
- **Weaker than Opus high/max:** its explanation of why the crossings sit near p − 17 is loose (Opus max correctly traced it to the starting error ≈ 2^−(p+4)); the PNG is small.

### Repeatability: is the trap fix real? (Unsloth v0.1.933, same model and settings, fresh chat each run)

| Run | Instructions | Effort | 256-bit result | ×4 method | Tokens | Finished in one go |
|---|---|---|---|---|---|---|
| First C++ run | v2 | Extra High | **242** (trap) | `mpfr_mul` with constant | 116K (~55K planning) | yes |
| v5 #1 | v5, hint lines removed | High | 241 | `mpfr_mul_ui` | 54K | yes |
| v5 #2 | v5, hint lines removed | High | 241 | `mpfr_mul_ui` | 66K | yes |
| v5 #3 | v5, hint lines removed | High | 241 | `mpfr_mul` with constant | 87K | yes |
| v2 rerun | v2 | High | 241 | `mpfr_mul_ui` | 100K | **no**: stopped after 27K tokens of planning, resumed with "continue" |

All runs report 36 / 115 / 241 or 242 as shown; for v5 #1 and the v2 rerun I also compared all 1,200 error values with the R run (exact match). For v5 #2 and #3 I checked the code and accuracy.csv only.

**What this shows, honestly:**
- **The trap fix is not only v5.** At High effort, v2 also avoided it. The first failure came at Extra High effort (or by chance); 4 of 4 High-effort runs avoided it.
- **v5 makes the runs cheaper and more reliable:** every v5 run finished in one go with 54K to 87K tokens. The v2 rerun spent 27K tokens in one planning block before writing any code, stopped, and needed 100K tokens in total.
- **v2 also wandered more:** it wrote four diagnostic programs to chase crashes caused by its own format and header mistakes (and wrongly blamed the MPFR build for one of them), and its legend sits inside the plot, against its own rules.
- **The faster multiply is not reliable without a hint:** 3 of 5 runs chose `mpfr_mul_ui`. The full v5 keeps that line.

# Part B: SOM in Python (iris, 8×5 grid)

Same prompt as Qwen's best SOM runs ([SOM v2 Python](PROMPTS.md#python)), same v3 instructions, separate folders, no access to Qwen's code or this repo. Every metric below was **recomputed by me** from each run's saved `som_weights.csv` and matches what the run printed.

| Run | Seed | QE | TE | Nodes | Purity | **Score** |
|---|---|---|---|---|---|---|
| **Qwen ISTA + IQ4_NL + MCP** (best local, v2 instructions) | 20261211 | 0.3724 | 0.0133 | 36 | 0.9733 | **9.5** |
| **Qwen, v5 instructions + llm_tools** | 42 | 0.3706 | 0.0267 | 35 | 0.9667 | **9.5** |
| Haiku 5.5 | 42 | 0.3679 | 0.0467 | 35 | 0.9600 | **9** |
| Sonnet 5.5 | 42 | 0.3679 | 0.0467 | 35 | 0.9600 | **9** |
| Opus 5.5 low | 42 | 0.3679 | 0.0467 | 35 | 0.9600 | **8.5** |
| Opus 5.5 high | 2026 | 0.3749 | 0.0267 | 35 | 0.9667 | **9.5** |
| Opus 5.5 max | 42 | 0.3667 | 0.0467 | 35 | 0.9600 | **10** |

| Run | Plain-loop check | Plots | HTML | Tokens | Calls | Time |
|---|---|---|---|---|---|---|
| Qwen (best, v2) | all steps, md5 rerun | ✓ | n/r | 47.5K | n/a | n/a |
| Qwen (v5 + llm_tools) | 5 steps, md5 rerun, tie rule | ✓, `check_figure` OK, 0 hidden points | ✗ | **30K** | n/a | ~3 min at 171 tok/s |
| Haiku | all steps + hand example | ✓ (3 PNGs) | ✗ | 90K | 13 | 2.9 min |
| Sonnet | all steps | ✓ | ✓ | 69K | 5 | 1.0 min |
| Opus low | 200 steps | ✓, final PNG not re-checked | ✗ | 64K | 6 | 1.7 min |
| Opus high | all steps + hand example | ✓ | ✓ | 80K | 16 | 2.6 min |
| Opus max | all steps + test maps for every metric | ✓, automated layout check | ✓, tested in Chrome | 223K | 72 | 20.4 min |

QE and TE depend on the seed and on z-scoring (population vs sample SD), so they are not a ranking by themselves. **Three models (Haiku, Sonnet, Opus low) chose seed 42 and the same random-draw order and produced the identical map**, although they laid the grid out differently (8×5 vs 5×8). That is an independent check that all three implemented the spec the same way. Opus max also used seed 42 but z-scored with the sample SD, so its numbers differ slightly.

<p align="center">
  <img src="../images/som_claude_opus_max.png" width="860" alt="Opus max SOM plots"><br>
  <em>Opus 5.5 max: U-matrix, jittered samples (colour and marker per species), Petal.Length component plane in cm, identical axes.</em>
</p>

### What stood out

| Run | Notable | Weak points |
|---|---|---|
| Qwen (best) | Stated its readings; bit-identical check plus md5 rerun; used the Stack Overflow archive for `imshow` orientation | Needed v2 prompt and instructions to get the plots right; earlier v1 runs misread the decay spec and hid points |
| Haiku | Hand example caught a mistake in its own expected value (code was right); cited numpy.org | No HTML; made one unrelated read-only tool call (listed scheduled tasks) and reported it |
| Sonnet | Fastest (1 min, 5 tool calls); noticed that the untrained map has lower QE than the trained one and explained why | No docs looked up |
| Opus low | Cheapest | Shortest reference check; did not view its final plot after moving the legend |
| Opus high | Stated every reading (8 rows × 5 cols, sample SD like R's `scale()`); TE before vs after training (0.86 → 0.027); cited matplotlib's `imshow` origin page, the same orientation trap Qwen solved via Stack Overflow | |
| Opus max | Learning curve; hand-made test maps for QE, TE, purity and U-matrix; jitter that keeps every point visible; automatic check that no title or label is clipped; component plane converted back to cm and checked against species means; saved the doc pages it read | ~3× the tokens and ~8× the time of Opus high. Its headless Chrome tried to reach accounts.google.com once (blocked by the network proxy; the page itself needs no network) |

**Fairness note:** the v2 prompt and instructions already contain the fixes learned from Qwen's earlier failures (decay applies to every parameter, jitter, legend outside, same orientation). So this tests how well each model follows a well-specified task, not whether it would avoid those traps unaided.

### Retest: Qwen with v5 instructions and `llm_tools`

After this comparison I turned the Claude runs' habits into [v5 instructions](INSTRUCTIONS.md) and the tested [`llm_tools`](../tools/README.md) plot checks, then reran the same prompt on Qwen (same model and settings, High effort, Unsloth Studio v0.1.933).

- **Plots:** Qwen used `grid_imshow`, `jitter_in_cells` and `check_figure`. Re-running its script through `check_figure` myself: **0 hidden points**. Among the Claude runs only Opus max reached that (the others had 4 to 37 of 150).
- **Docs:** it looked up `default_rng` in the newly added offline DevDocs NumPy archive.
- **Efficiency:** 30K tokens, down from 47.5K for the best v2 run, same 9.5 score.
- **Reproducibility:** I re-ran its script on a different machine and got byte-identical CSVs (same md5 as on the user's PC).
- **Still weaker than Opus high/max:** reference check over 5 steps instead of all 10,000 (the prompt says "a few steps", v5 says the full run; Qwen followed the prompt), init rows drawn with replacement without saying so, and a small `zip` bug that left the samples panel without axis labels.

<p align="center">
  <img src="../images/som_python_qwen_v5.png" width="860" alt="Qwen v5 SOM plots"><br>
  <em>Qwen with v5 + llm_tools: same orientation in all panels, every point visible, legend outside.</em>
</p>

**Second retest on Unsloth Studio v0.1.934** (same model, v5, `llm_tools`, High effort; [code](../code/som_python_v5_934/), [results](../results/som_python_v5_934/)): score 9, 86K tokens, 165 tok/s.

- Better than the v0.1.933 run: reference loop over all 10,000 steps (as v5 asks), axis labels on every panel.
- Worse: three of its own bugs on the way (all caught by its own tests and a cited Wikipedia lookup), so almost 3× the tokens; it showed QE before/after (rises from a data-row init) instead of TE (0.78 → 0).
- Speed was the same (165 vs 171 tok/s).
- Two repeats on v0.1.934 used 28K (score 9.5) and 58K (score 9) tokens. Run 19 even reproduced the v0.1.933 map exactly. So run 17's 86K was run-to-run spread, not the update (see the version table in [RESULTS](RESULTS.md)).

<p align="center">
  <img src="../images/som_python_qwen_v5_934.png" width="860" alt="Qwen v5 SOM plots on Unsloth v0.1.934"><br>
  <em>v0.1.934 run (seed 20261212): setosa block on top, U-matrix boundary at rows 5 to 6, Petal.Length rising toward virginica.</em>
</p>

# Takeaways (both tasks)

1. **The hidden trap first separated local from frontier.** Every Claude model, Haiku included, kept all temporaries at the run's precision; Qwen's first run did not. In later runs at High effort Qwen avoided it 4 of 4 times, with v5 (hint removed) and with v2; v5 mainly made the runs cheaper and more reliable (see the repeatability table). Nobody was told about the trap.
2. **Every model, local and frontier, corrected my wrong expectation** with a sound explanation. Quality of that explanation grew with model size and effort.
3. **Effort buys verification, not correctness.** All Opus levels got the same answers. Higher effort added independent checks (4096-bit, closed form, bit-identical comparisons) and better plots. Max effort cost ~3× the tokens of low for the same numbers.
4. **The local model is competitive.** Qwen (3B active parameters, free, offline) scored 9, level with Haiku, and its R and Python runs scored 8.5 and 9.5. Running the same task in a second language closed most of the gap.
5. **Tools closed the plot gap.** With v5 instructions and the `llm_tools` checks, Qwen's plots passed the same automated check that only Opus max passed among the Claude runs, using 30K tokens.
6. **On the SOM task, local and frontier were level.** With a well-specified prompt, Qwen's best run (9.5) matched Opus high and beat Haiku, Sonnet and Opus low. Every Claude run got the plots right on the first try; Qwen needed two prompt and instruction revisions to get there.
7. **Long planning at maximum effort appears in both families.** Opus max wrote no files for ~10 minutes; Qwen at Extra High spent ~55K tokens planning. "Plan briefly" helps Qwen; for Claude, high effort was the sweet spot here.

# Files

Precision runs: [`results/claude_runs/`](../results/claude_runs/). SOM runs: [`results/claude_som/`](../results/claude_som/). Source, CSVs and PNGs; interactive HTML files left out for size.

# Local Qwen vs Claude models: high-precision C++ task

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
| Qwen (local) | 36 / 115 / 242 | 53-bit only | ✗ | ✓ | ✓ | ✗ (overlaps a curve) | 116K | n/a | n/a | **9** |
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

## Takeaways

1. **The hidden trap separated local from frontier.** Every Claude model, Haiku included, kept all temporaries at the run's precision; Qwen did not. Nobody was told about the trap.
2. **Every model, local and frontier, corrected my wrong expectation** with a sound explanation. Quality of that explanation grew with model size and effort.
3. **Effort buys verification, not correctness.** All Opus levels got the same answers. Higher effort added independent checks (4096-bit, closed form, bit-identical comparisons) and better plots. Max effort cost ~3× the tokens of low for the same numbers.
4. **The local model is competitive.** Qwen (3B active parameters, free, offline) scored 9, level with Haiku, and its R and Python runs scored 8.5 and 9.5. Running the same task in a second language closed most of the gap.
5. **Long planning at maximum effort appears in both families.** Opus max wrote no files for ~10 minutes; Qwen at Extra High spent ~55K tokens planning. "Plan briefly" helps Qwen; for Claude, high effort was the sweet spot here.

## Files

Each run's source, CSVs and PNG are in [`results/claude_runs/`](../results/claude_runs/) (interactive HTML files left out for size).

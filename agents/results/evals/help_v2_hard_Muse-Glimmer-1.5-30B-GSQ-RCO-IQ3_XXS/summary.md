# What helps the builder: a longer text, a library, or both?

The tasks of the hard exam, written by Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS in up to four ways, checked by plain code. How it works: [help_exam.py](../../../evals/help_exam.py)

| | short text | short text + library |
|---|---|---|
| **Right programs** | **27 of 32** | **28 of 32** |
| C++ | 14 of 16 | 14 of 16 |
| Julia | 13 of 16 | 14 of 16 |
| Deep zoom | 8 of 8 | 8 of 8 |
| Islands | 6 of 8 | 6 of 8 |
| Centres | 5 of 8 | 6 of 8 |
| Road into chaos | 8 of 8 | 8 of 8 |
| Minutes for one program (middle of all) | 4.8 | 4.8 |
| Tokens for one program (middle of all) | 15,193 | 13,667 |
| Tool calls for one program (middle of all) | 20 | 24 |
| Commands that failed, for each program | 2.7 | 3.0 |
| Searches, for each program | - | 2.6 |
| Stopped by the limit of tool calls or tokens | 2 | 3 |

| Help | Right with it | Right without it | Gain | Luck |
|---|---|---|---|---|
| The library | 28 of 32 | 27 of 32 | +1 | 50 in 100 |

What it looked up:

- 32 of 32 programs with a library used it, 82 searches in all, 0.9 seconds for one (middle of all). Sorted by rerank: 76, nothing: 6
- Passages came from wikipedia_en_all_maxi_2026-08.zim (86), stackoverflow.com_en_all_2026-07.zim (81), devdocs_en_julia_2026-11.zim (28), scicomp.stackexchange.com_en_all_2026-10.zim (7), stats.stackexchange.com_en_all_2026-10.zim (2)
- First searches: "Mandelbrot escape criterion |z|>2 iteration count"; "Mandelbrot main cardioid interior test formula q"; "dynatomic polynomial period centres Mandelbrot number roots Mobius"; "superstable period doubling quartic map 1 - a x^4 Feigenbaum"; "Julia BigFloat precision setprecision arbitrary precision arithmetic"; "Mandelbrot set escape criterion |z| > 2 iteration z = z^2 + c"; "Mandelbrot set period centres polynomial z_{n+1}=z_n^2+c root"; "Feigenbaum constant period doubling quartic map 1 - a x^4 accumulation point"; "Mandelbrot iteration escape criterion |z| > 2"; "dynatomic polynomial period Mandelbrot centre number roots"; "doubling map period doubling Feigenbaum constant quartic map"; "Julia BigFloat parse setprecision arbitrary precision"

What went wrong:

- short, centres_julia_2: list: 1 of 2010 centres are missing; numbers: centres is 2009, right is 2010
- short, islands_cpp_4: numbers: total is 318090417, right is 2495175758
- short, centres_cpp_4: list: 1 of 2010 centres are missing; numbers: centres is 2009, right is 2010
- short, islands_julia_4: list: 200 of 200 islands are wrong, the first one is number 1: [48303767, 0, 14469, 4930, 15550], right is [101233419, 0, 19806, 2909, 17571]; numbers: islands is 95361, right is 55641; single is 56583, right is 43566
- short, centres_julia_4: runs: there is no centres.jl
- short_library, centres_julia_2: list: 16 of 2010 centres are missing; numbers: centres is 1994, right is 2010; real is 168, right is 170
- short_library, islands_cpp_3: list: 2 of 200 islands are wrong, the first one is number 2: [6975, 15031, 15141, 1713, 1832], right is [6974, 15031, 15141, 1723, 1832]; numbers: islands is 55639, right is 55641; single is 43564, right is 43566
- short_library, centres_cpp_4: runs: ./centres: stopped. TIMEOUT: stopped after 120 s
- short_library, islands_julia_4: list: 1 of 200 islands are wrong, the first one is number 1: [101251851, 0, 19806, 2909, 17571], right is [101233419, 0, 19806, 2909, 17571]

Rule fixed before the first run: with fewer than 5 wrong programs in the short way the exam is too easy to show a gain. The library goes on from the easy to the hard tasks if it costs at most 2 right programs. A help goes into the pipeline if its luck is below 5 in 100. If not, the short text without a library stays.

**The library has no gain that can be shown, so it stays out: +1 right programs of 32.**

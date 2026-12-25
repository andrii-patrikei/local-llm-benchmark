# What helps the builder: a longer text, a library, or both?

The tasks of the code exam, written by Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS in up to four ways, checked by plain code. How it works: [help_exam.py](../../../evals/help_exam.py)

| | short text | short text + library |
|---|---|---|
| **Right programs** | **24 of 24** | **24 of 24** |
| Python | 6 of 6 | 6 of 6 |
| R | 6 of 6 | 6 of 6 |
| Julia | 6 of 6 | 6 of 6 |
| C++ | 6 of 6 | 6 of 6 |
| SOM | 12 of 12 | 12 of 12 |
| Mandelbrot | 12 of 12 | 12 of 12 |
| Minutes for one program (middle of all) | 2.0 | 2.3 |
| Tokens for one program (middle of all) | 7,326 | 7,536 |
| Tool calls for one program (middle of all) | 15 | 16 |
| Commands that failed, for each program | 1.0 | 1.0 |
| Searches, for each program | - | 2.0 |
| Stopped by the limit of tool calls or tokens | 0 | 0 |

| Help | Right with it | Right without it | Gain | Luck |
|---|---|---|---|---|
| The library | 24 of 24 | 24 of 24 | +0 | 100 in 100 |

What it looked up:

- 24 of 24 programs with a library used it, 49 searches in all, 0.2 seconds for one (middle of all). Sorted by bm25: 40, rerank: 9
- Passages came from stackoverflow.com_en_all_2026-07.zim (70), wikipedia_en_all_maxi_2026-08.zim (38), devdocs_en_julia_2026-11.zim (11), stats.stackexchange.com_en_all_2026-10.zim (8), scicomp.stackexchange.com_en_all_2026-10.zim (7), devdocs_en_r_2026-10.zim (5)
- First searches: "self organizing map Kohonen learning rate sigma decay exponential"; "Mandelbrot set escape time iteration z squared plus c escape radius 2"; "self organizing map SOM learning rate decay sigma neighborhood Gaussian"; "Mandelbrot set escape time iteration z=z^2+c |z|>2"; "self-organizing map SOM best matching unit neighborhood Gaussian learning rate d"; "Julia parallel threads pmap Threads nthreads"; "self organizing map learning rate decay sigma neighborhood Gaussian"; "Mandelbrot escape time iteration z squared plus c escape radius 2"; "self-organizing map Kohonen learning rate neighborhood Gaussian"; "Mandelbrot set escape iteration count z squared c magnitude 2"; "self-organizing map SOM best matching unit learning rate neighborhood Gaussian"; "R parallel mclapply vectorised iteration Mandelbrot escape time"

What went wrong:

- nothing

Rule fixed before the first run: with fewer than 5 wrong programs in the short way the exam is too easy to show a gain. The library goes on from the easy to the hard tasks if it costs at most 2 right programs. A help goes into the pipeline if its luck is below 5 in 100. If not, the short text without a library stays.

**Only 0 programs of the short way were wrong: too easy to show a gain.**

**The library: +0 right programs of 24. It goes on to the hard tasks.**

# What helps the builder: a longer text, a library, or both?

The tasks of the code exam, written by Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS in up to four ways, checked by plain code. How it works: [help_exam.py](../../../evals/help_exam.py)

| | long text + library |
|---|---|
| **Right programs** | **3 of 4** |
| Julia | 2 of 2 |
| C++ | 1 of 2 |
| SOM | 1 of 2 |
| Mandelbrot | 2 of 2 |
| Minutes for one program (middle of all) | 1.8 |
| Tokens for one program (middle of all) | 7,184 |
| Tool calls for one program (middle of all) | 20 |
| Commands that failed, for each program | 1.2 |
| Searches, for each program | 0.0 |
| Stopped by the limit of tool calls or tokens | 0 |

What it looked up:

- 0 of 4 programs with a library used it, 0 searches in all, - seconds for one (middle of all). Sorted by nothing

What went wrong:

- long_library, som_cpp_1: picture: map.png is 1320 pixels wide

Rule fixed before the first run: with fewer than 5 wrong programs in the short way the exam is too easy. A help goes into the pipeline if its luck is below 5 in 100. If not, the short text without a library stays.

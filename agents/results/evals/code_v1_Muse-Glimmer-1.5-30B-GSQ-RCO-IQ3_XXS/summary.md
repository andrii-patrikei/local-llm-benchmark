# The code exam: which local model is the better programmer?

The same two tasks in four languages, checked by plain code. How it works: [code_exam.py](../../../evals/code_exam.py)

| | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS |
|---|---|
| **Solved: everything right** | **24 of 24** |
| All numbers right | 24 of 24 |
| Solved in Python | 6 of 6 |
| Solved in R | 6 of 6 |
| Solved in Julia | 6 of 6 |
| Solved in C++ | 6 of 6 |
| Solved: SOM | 12 of 12 |
| Solved: Mandelbrot | 12 of 12 |
| Minutes until one program was done (middle of all) | 1.9 |
| Minutes for all of them, several at the same time | 17 |
| Tokens for one program (middle of all) | 6,074 |
| Tokens per second in one chat | 60 |
| Commands that failed, for each program | 1.0 |
| Looks at pictures, for each program | 1.5 |
| Did not end by itself | 0 |
| C++ programs with compiler warnings | 0 |

How fast are the programs? Seconds, the middle of the programs with right numbers, each alone on the machine with 4 threads. In brackets the largest memory in MB.

| Program | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS |
|---|---|
| SOM, Python | 0.29 (19) |
| SOM, R | 0.75 (80) |
| SOM, Julia | 0.77 (274) |
| SOM, C++ | 0.02 (-) |
| Mandelbrot, Python | 2.18 (136) |
| Mandelbrot, R | 6.13 (593) |
| Mandelbrot, Julia | 1.15 (293) |
| Mandelbrot, C++ | 0.39 (5) |

What went wrong:

- nothing

Rule fixed before the first run: Muse builds in the new pipeline if it solves at least as many programs as Qwen, minus 2 of 24.

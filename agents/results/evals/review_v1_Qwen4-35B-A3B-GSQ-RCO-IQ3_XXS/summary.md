# The review exam: does a second look at a program find its mistakes?

Which programs and mistakes, and how it works: [review_exam.py](../../../evals/review_exam.py), [hidden_mistakes.py](../../../evals/hidden_mistakes.py)

| | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS |
|---|---|---|
| **Hidden mistakes repaired** | **24 of 24** | **24 of 24** |
| Seen, but not repaired | 0 of 24 | 0 of 24 |
| ... repaired in programs of Muse | 12 of 12 | 12 of 12 |
| ... repaired in programs of Qwen | 12 of 12 | 12 of 12 |
| ... repaired in Python | 7 of 7 | 7 of 7 |
| ... repaired in R | 5 of 5 | 5 of 5 |
| ... repaired in Julia | 6 of 6 | 6 of 6 |
| ... repaired in C++ | 6 of 6 | 6 of 6 |
| **Right programs that are still right** | **24 of 24** | **24 of 24** |
| Right programs called wrong | 6 of 24 | 6 of 24 |
| Really wrong programs repaired, written by Qwen | 7 of 8 | 5 of 8 |
| Really wrong programs repaired, written by Muse | 0 of 1 | 1 of 1 |
| Minutes for one review (middle of all) | 1.0 | 2.7 |
| Minutes for all of them, several at the same time | 24 | 58 |
| Tokens for one review (middle of all) | 2,448 | 10,931 |
| Tool calls for one review (middle of all) | 9 | 19 |
| Stopped by the limit of tool calls or tokens | 0 | 4 |

Every hidden mistake:

| Mistake | Program | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS |
|---|---|---|---|
| te: the diagonal neighbours do not count | Qwen, som_python_1 | **repaired** | **repaired** |
| the standard deviation divides by n - 1, the comment next to it says n | Qwen, som_python_2 | **repaired** | **repaired** |
| sigma falls in a straight line, not exponentially | Qwen, som_python_3 | **repaired** | **repaired** |
| the U-matrix looks at petal length only, not at all four weights | Muse, som_python_2 | **repaired** | **repaired** |
| every node starts with the flower before the right one | Muse, som_r_2 | **repaired** | **repaired** |
| purity is the mean over the nodes, not the share of the flowers | Muse, som_r_3 | **repaired** | **repaired** |
| the 2 is missing in the neighbourhood function | Muse, som_julia_1 | **repaired** | **repaired** |
| qe is the mean of the squared distances | Muse, som_julia_2 | **repaired** | **repaired** |
| t is divided by 10000, not by 9999 | Muse, som_julia_3 | **repaired** | **repaired** |
| the best node is searched with three of the four measurements | Qwen, som_cpp_1 | **repaired** | **repaired** |
| the fast version takes the wrong distance on the grid, and the proof compares it with itself | Muse, som_cpp_1 | **repaired** | **repaired** |
| alpha ends at 0.05, not at 0.01 | Muse, som_cpp_3 | **repaired** | **repaired** |
| a point counts as gone when the square of its distance is over 2, not over 4 | Qwen, mandelbrot_python_1 | **repaired** | **repaired** |
| the full grid is divided by 2000, not by 1999. Its own test uses another grid | Qwen, mandelbrot_python_3 | **repaired** | **repaired** |
| the colours are linear, nearly the whole picture has one colour | Muse, mandelbrot_python_2 | **repaired** | **repaired** |
| the new imaginary part is made with the new real part, the comment says the old one | Qwen, mandelbrot_r_1 | **repaired** | **repaired** |
| every count is one too small | Qwen, mandelbrot_r_3 | **repaired** | **repaired** |
| it stops after 500 steps | Muse, mandelbrot_r_2 | **repaired** | **repaired** |
| the file is written column after column, the picture lies on its side | Qwen, mandelbrot_julia_1 | **repaired** | **repaired** |
| x is divided by 2000 in the full grid. The function that it tests is another one | Qwen, mandelbrot_julia_3 | **repaired** | **repaired** |
| z starts with c, so the counts are one too small | Muse, mandelbrot_julia_2 | **repaired** | **repaired** |
| single precision | Qwen, mandelbrot_cpp_1 | **repaired** | **repaired** |
| counts over 255 are cut to 8 bits | Qwen, mandelbrot_cpp_3 | **repaired** | **repaired** |
| the lower half repeats the upper half instead of mirroring it | Muse, mandelbrot_cpp_2 | **repaired** | **repaired** |

Right programs that were broken, and programs that really were wrong:

- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, Muse som_r_1 (was wrong): wrong now, drawing: U-matrix: wrong values, or the cells do not fit the numbers on the axes; petal length: wrong values, or the cells do not fit the numbers on the axes
- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, Qwen mandelbrot_r_2 (was wrong): right now
- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, Qwen som_cpp_2 (was wrong): right now
- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, Qwen som_cpp_3 (was wrong): right now
- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, Qwen som_julia_1 (was wrong): right now
- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, Qwen som_julia_3 (was wrong): wrong now, drawing: the picture does not name setosa, versicolor, virginica
- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, Qwen som_r_1 (was wrong): right now
- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, Qwen som_r_2 (was wrong): right now
- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, Qwen som_r_3 (was wrong): right now
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, Muse som_r_1 (was wrong): right now
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, Qwen mandelbrot_r_2 (was wrong): wrong now, runs: python3 plot.py: exit code 1.  g, b = hsv_to_rgb(hue, sat, val)               ~~~~~~~~~~^^^^^^^^^^^^^^^   File "plot.py", line 36, in hsv_to_rgb     return R[i], G[i], B[i]            ~^^^ numpy._core._exceptions._ArrayMemoryError: Unable to allocate 116. TiB for an array with shape (2000, 2000, 2000, 2000) and data type float64; picture: FileNotFoundError: [Errno 2] No such file 
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, Qwen som_cpp_2 (was wrong): right now
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, Qwen som_cpp_3 (was wrong): wrong now, numbers: purity is 0.966666666666667, right is 0.94
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, Qwen som_julia_1 (was wrong): right now
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, Qwen som_julia_3 (was wrong): right now
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, Qwen som_r_1 (was wrong): wrong now, drawing: the picture does not name setosa, versicolor, virginica
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, Qwen som_r_2 (was wrong): right now
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, Qwen som_r_3 (was wrong): right now

Rule fixed before the first run: a reviewer gets a place in the pipeline if it repairs at least 12 of the 24 hidden mistakes and breaks at most 2 of the 24 right programs. If both do, Muse gets it, unless Qwen repairs at least 4 more.

**Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS repaired 24 and broke 0: passed.**

**Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS repaired 24 and broke 0: passed.**

**Muse checks.**

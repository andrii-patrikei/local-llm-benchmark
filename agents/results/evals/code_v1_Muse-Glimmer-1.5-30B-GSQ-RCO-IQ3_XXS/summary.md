# The code exam: which local model is the better programmer?

The same two tasks in four languages, checked by plain code. How it works: [code_exam.py](../../../evals/code_exam.py)

| | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS |
|---|---|---|
| **Solved: everything right** | **24 of 24** | **17 of 24** |
| All numbers right | 24 of 24 | 17 of 24 |
| Solved in Python | 6 of 6 | 6 of 6 |
| Solved in R | 6 of 6 | 2 of 6 |
| Solved in Julia | 6 of 6 | 5 of 6 |
| Solved in C++ | 6 of 6 | 4 of 6 |
| Solved: SOM | 12 of 12 | 6 of 12 |
| Solved: Mandelbrot | 12 of 12 | 11 of 12 |
| Minutes until one program was done (middle of all) | 1.9 | 5.2 |
| Minutes for all of them, several at the same time | 17 | 47 |
| Tokens for one program (middle of all) | 6,074 | 20,989 |
| Tokens per second in one chat | 60 | 76 |
| Commands that failed, for each program | 1.0 | 3.2 |
| Looks at pictures, for each program | 1.5 | 1.5 |
| Stopped by the limit of tool calls or tokens | 1 | 15 |
| C++ programs with compiler warnings | 0 | 0 |

How fast are the programs? Seconds, the middle of the programs with right numbers, each alone on the machine with 4 threads. In brackets the largest memory in MB.

| Program | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS |
|---|---|---|
| SOM, Python | 0.29 (19) | 0.55 (19) |
| SOM, R | 0.75 (80) | - |
| SOM, Julia | 0.77 (274) | 1.15 (280) |
| SOM, C++ | 0.02 (-) | 0.02 (-) |
| Mandelbrot, Python | 2.18 (136) | 1.29 (88) |
| Mandelbrot, R | 6.13 (593) | 6.35 (552) |
| Mandelbrot, Julia | 1.15 (293) | 1.57 (270) |
| Mandelbrot, C++ | 0.39 (5) | 0.70 (9) |

What went wrong:

- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, mandelbrot_r_2: runs: python3 plot.py: exit code 2. python3: can't open file '~/LLMs/local-llm-benchmark/agents/runs/code_exam/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/mandelbrot_r_2/test/plot.py': [Errno 2] No such file or directory; picture: FileNotFoundError: [Errno 2] No such file or directory: 'mandelbrot.png'
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, som_cpp_2: runs: python3 plot.py: exit code 2. python3: can't open file '~/LLMs/local-llm-benchmark/agents/runs/code_exam/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/som_cpp_2/test/plot.py': [Errno 2] No such file or directory; numbers: purity is 0.218269841269841, right is 0.953333; picture: FileNotFoundError: [Errno 2] No such file or directory: 'map.png'
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, som_cpp_3: numbers: purity is 0.966666666666667, right is 0.94
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, som_julia_1: runs: julia -t 4 som.jl: exit code 1. mod::Module, _path::String)    @ Base ./Base.jl:309  [5] exec_options(opts::Base.JLOptions)    @ Base ./client.jl:344  [6] _start()    @ Base ./client.jl:577 in expression starting at ~/LLMs/local-llm-benchmark/agents/runs/code_exam/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/som_julia_1/test/som.jl:428; map: FileNotFoundError: [Errno 2] No such file or directory: 'weights.csv'; nodes: FileNotFoundError: [Errno 2] No such file or directory: 'nodes.csv'; numbers: FileNotFoundError: [Errno 2] No such file or directory: 'results.json'; picture: FileNotFoundError: [Errno 2]
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, som_r_1: runs: python3 plot.py: exit code 2. python3: can't open file '~/LLMs/local-llm-benchmark/agents/runs/code_exam/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/som_r_1/test/plot.py': [Errno 2] No such file or directory; map: weights.csv does not have the nodes 0 to 39 with their row and column; picture: FileNotFoundError: [Errno 2] No such file or directory: 'map.png'
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, som_r_2: runs: python3 plot.py: exit code 1. layout problems, see above; picture: FileNotFoundError: [Errno 2] No such file or directory: 'map.png'
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, som_r_3: runs: python3 plot.py: exit code 2. python3: can't open file '~/LLMs/local-llm-benchmark/agents/runs/code_exam/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/som_r_3/test/plot.py': [Errno 2] No such file or directory; picture: FileNotFoundError: [Errno 2] No such file or directory: 'map.png'

Rule fixed before the first run: Muse builds in the new pipeline if it solves at least as many programs as Qwen, minus 2 of 24.

**Muse solved 24, Qwen 17 of 24: Muse builds.**

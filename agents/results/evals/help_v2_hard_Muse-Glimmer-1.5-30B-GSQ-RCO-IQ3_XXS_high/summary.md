# What helps the builder: a longer text, a library, or both?

The tasks of the hard exam, written by Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS_high in up to four ways, checked by plain code. How it works: [help_exam.py](../../../evals/help_exam.py)

| | short text |
|---|---|
| **Right programs** | **30 of 32** |
| C++ | 16 of 16 |
| Julia | 14 of 16 |
| Deep zoom | 8 of 8 |
| Islands | 8 of 8 |
| Centres | 6 of 8 |
| Road into chaos | 8 of 8 |
| Minutes for one program (middle of all) | 11.0 |
| Tokens for one program (middle of all) | 32,430 |
| Tool calls for one program (middle of all) | 34 |
| Commands that failed, for each program | 2.5 |
| Searches, for each program | - |
| Stopped by the limit of tool calls or tokens | 2 |

What went wrong:

- short, centres_julia_1: runs: there is no centres.jl
- short, centres_julia_2: runs: julia -t 4 centres.jl: exit code 1. lined]  [3] main()    @ Main ~/centres.jl:258  [4] top-level scope    @ ~/centres.jl:312  [5] include(mod::Module, _path::String)    @ Base ./Base.jl:309  [6] exec_options(opts::

Rule fixed before the first run: with fewer than 5 wrong programs in the short way the exam is too easy to show a gain. The library goes on from the easy to the hard tasks if it costs at most 2 right programs. A help goes into the pipeline if its luck is below 5 in 100. If not, the short text without a library stays.

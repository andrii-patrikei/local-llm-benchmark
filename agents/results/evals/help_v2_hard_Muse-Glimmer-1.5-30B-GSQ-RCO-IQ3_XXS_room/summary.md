# What helps the builder: a longer text, a library, or both?

The tasks of the hard exam, written by Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS_room in up to four ways, checked by plain code. How it works: [help_exam.py](../../../evals/help_exam.py)

| | short text |
|---|---|
| **Right programs** | **29 of 32** |
| C++ | 15 of 16 |
| Julia | 14 of 16 |
| Deep zoom | 8 of 8 |
| Islands | 6 of 8 |
| Centres | 7 of 8 |
| Road into chaos | 8 of 8 |
| Minutes for one program (middle of all) | 5.0 |
| Tokens for one program (middle of all) | 15,042 |
| Tool calls for one program (middle of all) | 22 |
| Commands that failed, for each program | 2.8 |
| Searches, for each program | - |
| Stopped by the limit of tool calls or tokens | 1 |

What went wrong:

- short, centres_julia_1: list: 219 of 2010 centres are missing; numbers: centres is 1791, right is 2010; real is 123, right is 170
- short, islands_cpp_3: numbers: total is 318090417, right is 2495175758
- short, islands_julia_3: numbers: total is 318090417, right is 2495175758

Rule fixed before the first run: with fewer than 5 wrong programs in the short way the exam is too easy to show a gain. The library goes on from the easy to the hard tasks if it costs at most 2 right programs. A help goes into the pipeline if its luck is below 5 in 100. If not, the short text without a library stays.

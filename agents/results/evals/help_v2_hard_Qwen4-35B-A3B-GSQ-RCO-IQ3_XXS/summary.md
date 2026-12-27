# What helps the builder: a longer text, a library, or both?

The tasks of the hard exam, written by Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS in up to four ways, checked by plain code. How it works: [help_exam.py](../../../evals/help_exam.py)

| | short text |
|---|---|
| **Right programs** | **1 of 8** |
| C++ | 1 of 8 |
| Islands | 1 of 4 |
| Centres | 0 of 4 |
| Minutes for one program (middle of all) | 18.1 |
| Tokens for one program (middle of all) | 80,481 |
| Tool calls for one program (middle of all) | 26 |
| Commands that failed, for each program | 1.6 |
| Searches, for each program | - |
| Stopped by the limit of tool calls or tokens | 7 |

What went wrong:

- short, centres_cpp_1: runs: there is no centres.cpp
- short, islands_cpp_2: numbers: total is 318090417, right is 2495175758
- short, centres_cpp_2: runs: there is no centres.cpp
- short, islands_cpp_3: numbers: total is 318090417, right is 2495175758
- short, centres_cpp_3: runs: there is no centres.cpp
- short, islands_cpp_4: list: 200 of 200 islands are wrong, the first one is number 1: [8229907, 0, 19384, 9361, 10275], right is [101233419, 0, 19806, 2909, 17571]; numbers: islands is 2041, right is 55641; single is 895, right is 43566
- short, centres_cpp_4: list: 3 numbers are not a centre of period 12, or off by more than 1e-13; 325 are in the list twice; 689 of 2010 centres are missing; numbers: centres is 1649, right is 2010; real is 182, right is 170

Rule fixed before the first run: with fewer than 5 wrong programs in the short way the exam is too easy to show a gain. The library goes on from the easy to the hard tasks if it costs at most 2 right programs. A help goes into the pipeline if its luck is below 5 in 100. If not, the short text without a library stays.

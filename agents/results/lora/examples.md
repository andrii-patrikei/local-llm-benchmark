# Examples for the small model

**256 examples** from 285 solved claims (there are 285). The big Qwen was right in 272 of 285 (95%).

Solved by: Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf. An example has at most 14,000 tokens.

| Why a solution was not used | Claims |
|---|---|
| number not in the outputs | 16 |
| wrong | 13 |

| Data | Solved | Right | Examples |
|---|---|---|---|
| som_digits | 100 | 97 | 92 |
| som_wine | 99 | 94 | 88 |
| som_cells | 86 | 81 | 76 |

| True answer | Solved | Right | Examples |
|---|---|---|---|
| SUPPORTED | 103 | 103 | 95 |
| PARTLY_SUPPORTED | 26 | 26 | 25 |
| REJECTED | 126 | 124 | 117 |
| INCONCLUSIVE | 30 | 19 | 19 |

| Kind of claim | Solved | Right | Examples |
|---|---|---|---|
| exact | 12 | 12 | 12 |
| classes | 12 | 12 | 12 |
| 2 parts | 27 | 27 | 26 |
| no change | 15 | 15 | 13 |
| which is larger | 18 | 17 | 16 |
| untestable | 30 | 19 | 19 |
| share of seeds | 39 | 39 | 33 |
| unseen data | 6 | 6 | 6 |
| 3 parts | 13 | 13 | 13 |
| relation | 6 | 6 | 6 |
| own code | 6 | 6 | 6 |
| scan | 17 | 17 | 16 |
| at least | 36 | 35 | 34 |
| direction | 48 | 48 | 44 |

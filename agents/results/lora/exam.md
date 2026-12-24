# The exam: 49 claims with known answers

A model gets a claim, writes and runs scripts, and gives a verdict. No reviewer. What the training is about: [lora](../../lora/README.md)

| Model | Iris maps | Movement | Fractals | Together | Tokens per claim | Seconds per claim |
|---|---|---|---|---|---|---|
| The big one: Qwen4-35B-A3B | 22 of 24 | 11 of 12 | 13 of 13 | **46 of 49** | 4,990 | 217 |
| Small: Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | 23 of 24 | 11 of 12 | 13 of 13 | **47 of 49** | 1,827 | 33 |
| No work at all: always SUPPORTED | 8 of 24 | 5 of 12 | 8 of 13 | 21 of 49 | | |

What the wrong answers look like:

| Model | No verdict | Too positive | Too negative | Gave up (INCONCLUSIVE) | Other |
|---|---|---|---|---|---|
| The big one | 0 | 1 | 1 | 0 | 1 |
| Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | 0 | 0 | 1 | 0 | 1 |

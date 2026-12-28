# The exam: 49 claims with known answers

A model gets a claim, writes and runs scripts, and gives a verdict. No reviewer. What the training is about: [lora](../../lora/README.md)

| Model | Iris maps | Movement | Fractals | Together | Tokens per claim | Seconds per claim |
|---|---|---|---|---|---|---|
| The big one: Qwen4-35B-A3B | 22 of 24 | 11 of 12 | 13 of 13 | **46 of 49** | 4,990 | 217 |
| Small: Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | 23 of 24 | 11 of 12 | 13 of 13 | **47 of 49** | 1,827 | 33 |
| Small: 4B | 22 of 24 | 9 of 12 | 13 of 13 | **44 of 49** | 6,405 | 84 |
| Small: 2B | 7 of 24 | 2 of 12 | 8 of 13 | **17 of 49** | 7,687 | 47 |
| Small: 2B + our training (lora_20261228-1203) | 11 of 24 | 2 of 12 | 4 of 13 | **17 of 49** | 3,365 | 26 |
| Small: 4B + our training (lora_20261228-1227) | 16 of 24 | 5 of 12 | 11 of 13 | **32 of 49** | 3,396 | 48 |
| No work at all: always SUPPORTED | 8 of 24 | 5 of 12 | 8 of 13 | 21 of 49 | | |

Claim by claim:

| Model | Against | Better | Worse | p (luck alone) |
|---|---|---|---|---|
| 4B | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | 0 | 3 | 0.250 |
| 2B | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | 0 | 30 | 0.000 |
| 2B + our training (lora_20261228-1203) | 2B | 11 | 11 | 1.000 |
| 4B + our training (lora_20261228-1227) | 4B | 1 | 13 | 0.002 |

What the wrong answers look like:

| Model | No verdict | Too positive | Too negative | Gave up (INCONCLUSIVE) | Other |
|---|---|---|---|---|---|
| The big one | 0 | 1 | 1 | 0 | 1 |
| Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | 0 | 0 | 1 | 0 | 1 |
| 4B | 2 | 0 | 2 | 0 | 1 |
| 2B | 18 | 6 | 3 | 2 | 3 |
| 2B + our training (lora_20261228-1203) | 19 | 3 | 7 | 3 | 0 |
| 4B + our training (lora_20261228-1227) | 9 | 2 | 5 | 0 | 1 |

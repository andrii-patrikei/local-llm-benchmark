# Researcher idea quality: experts_qwen

- Task: som_iris  |  swarm: ~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
- Checker: ~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
- 3 ideas asked per role, 1 round(s); duplicates by embedding; 19 claims already tested
- Date: 20261221_104746

| Role | Proposed | Unique | Repeats tested (code) | Testable | New | Specific (0-2) | Interest (0-2) | Worth testing |
|---|---|---|---|---|---|---|---|---|
| biologist | 3 | 3 | 0 | 3/3 | 3/3 | 2.00 | 1.67 | 2 |
| mathematician | 3 | 3 | 0 | 3/3 | 3/3 | 2.00 | 1.67 | 3 |
| **All** | 6 | 6 | 0 | 6/6 | 6/6 | 2.00 | 1.67 | 5 |

Experts: 3/6 ideas cite a passage they were shown; 0 invented ids (checked by code; it does not prove the passage supports the idea).

Swarm time: 14.7 s; checker time: 15.6 s.

## Worth testing (lowest checker confidence first)

| # | Role | Hypothesis | Checker predicts | Conf. | Interest |
|---|---|---|---|---|---|
| 1 | biologist | There is a critical period for map plasticity in the SOM: if the map is trained normally for 5,000 steps, then one species is removed entire | PARTLY_SUPPORTED | 0.4 | 1 |
| 2 | mathematician | The final node density tracks the input density raised to a power near 2/3 rather than exactly 1, because the SOM’s neighborhood dynamics sp | INCONCLUSIVE | 0.45 | 2 |
| 3 | biologist | Anderson's hybrid-origin claim predicts that the samples the SOM cannot place cleanly are not random: versicolor samples that sit in virgini | PARTLY_SUPPORTED | 0.5 | 2 |
| 4 | mathematician | As sigma decreases, the SOM undergoes a sharp topology-locking transition: above the transition, maps from different seeds are not alignment | PARTLY_SUPPORTED | 0.5 | 1 |
| 5 | mathematician | The stationary jitter of the weight cloud is governed by the ratio of final alpha to the squared effective neighborhood area, and once sigma | REJECTED | 0.62 | 2 |

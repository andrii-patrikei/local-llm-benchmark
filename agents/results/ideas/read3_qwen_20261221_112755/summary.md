# Researcher idea quality: read3_qwen

- Task: som_iris  |  swarm: ~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
- Checker: ~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
- 3 ideas asked per role, 3 round(s); duplicates by embedding; 19 claims already tested
- Date: 20261221_112755

| Role | Proposed | Unique | Repeats tested (code) | Testable | New | Specific (0-2) | Interest (0-2) | Worth testing |
|---|---|---|---|---|---|---|---|---|
| biologist | 10 | 10 | 0 | 10/10 | 9/10 | 1.90 | 1.70 | 8 |
| mathematician | 9 | 9 | 0 | 9/9 | 8/9 | 2.00 | 1.67 | 7 |
| **All** | 19 | 19 | 0 | 19/19 | 17/19 | 1.95 | 1.68 | 15 |

Experts: 13/19 ideas cite a passage they were shown; 0 invented ids (checked by code; it does not prove the passage supports the idea).

Swarm time: 44.8 s; checker time: 32.1 s.

## Worth testing (lowest checker confidence first)

| # | Role | Hypothesis | Checker predicts | Conf. | Interest |
|---|---|---|---|---|---|
| 1 | biologist | The samples that the SOM assigns to the wrong species (the versicolor/virginica boundary mismatches) are the same samples across seeds — the | PARTLY_SUPPORTED | 0.45 | 2 |
| 2 | biologist | In the SOM, versicolor flowers that fall in non-versicolor nodes (i.e., in setosa or virginica territory) are systematically more 'extreme'  | PARTLY_SUPPORTED | 0.45 | 1 |
| 3 | mathematician | As sigma shrinks during training, the map passes through a sharp topological phase transition: the number of BMU nodes that change identity  | PARTLY_SUPPORTED | 0.5 | 2 |
| 4 | biologist | The 'critical period' closure of map reorganisation coincides with the sigma value at which the neighbourhood radius drops below the typical | SUPPORTED | 0.55 | 2 |
| 5 | biologist | Anderson's hybrid-origin claim for versicolor predicts that the samples the SOM cannot cleanly assign are not scattered across the versicolo | PARTLY_SUPPORTED | 0.55 | 2 |
| 6 | mathematician | The map trained on iris has multiple metastable topological states (different mirror-image or fold configurations) that are equally stable u | PARTLY_SUPPORTED | 0.55 | 2 |
| 7 | mathematician | The final SOM configuration has a discrete set of stable attractors (topological variants related by reflections and folds), and the probabi | PARTLY_SUPPORTED | 0.55 | 1 |
| 8 | biologist | Removing setosa entirely from the training data causes the remaining versicolor and virginica nodes to expand and reorganise into TWO distin | PARTLY_SUPPORTED | 0.6 | 2 |
| 9 | biologist | If the SOM acts like a developing cortical map with a critical period (W2153065561), then the specific identity of which versicolor samples  | SUPPORTED | 0.6 | 2 |
| 10 | mathematician | The transition from a disordered to an ordered map as sigma decreases through the training schedule is not gradual but passes through a shar | REJECTED | 0.6 | 2 |
| 11 | biologist | If versicolor is removed from training for 2000 steps starting at step 8000 (after the critical period, when sigma has already decayed below | SUPPORTED | 0.62 | 1 |
| 12 | mathematician | After training settles, the weight vectors keep moving in a stochastic cloud whose RMS displacement scales as the square root of the final l | REJECTED | 0.72 | 2 |
| 13 | biologist | Iris versicolor flowers that land on the versicolor/virginica boundary are not randomly distributed among versicolor samples: they are the v | SUPPORTED | 0.72 | 2 |
| 14 | mathematician | The wandering of a finished map is a diffusion: the RMS weight displacement over the last N steps grows like sqrt(N)*alpha, so doubling the  | SUPPORTED | 0.72 | 2 |
| 15 | mathematician | The transition from a topologically smooth map to a fragmented map (as sigma decreases) is a sharp phase transition, not a gradual change. D | REJECTED | 0.78 | 2 |

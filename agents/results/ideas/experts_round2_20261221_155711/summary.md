# Researcher idea quality: experts_round2

- Task: som_iris  |  swarm: ~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
- Checker: ~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
- 3 ideas asked per role, 2 round(s); duplicates by word overlap; 19 claims already tested
- Date: 20261221_155711

| Role | Proposed | Unique | Repeats tested (code) | Testable | New | Specific (0-2) | Interest (0-2) | Worth testing |
|---|---|---|---|---|---|---|---|---|
| biologist | 6 | 6 | 0 | 6/6 | 6/6 | 1.83 | 1.50 | 6 |
| mathematician | 6 | 6 | 0 | 6/6 | 6/6 | 1.83 | 1.83 | 6 |
| **All** | 12 | 12 | 0 | 12/12 | 12/12 | 1.83 | 1.67 | 12 |

Experts: 6/12 ideas cite a passage they were shown; 0 invented ids (checked by code; it does not prove the passage supports the idea).

Swarm time: 28.1 s; checker time: 23.8 s.

## Worth testing (lowest checker confidence first)

| # | Role | Hypothesis | Checker predicts | Conf. | Interest |
|---|---|---|---|---|---|
| 1 | biologist | Versicolor flowers that fall in virginica or setosa nodes (the ~233 mismatches) are morphologically more extreme on feature 3 (petal width)  | INCONCLUSIVE | 0.35 | 1 |
| 2 | mathematician | The transition from a fluid map (sigma large, nodes still reshuffling) to a locked map (sigma small, nodes frozen in place) is sharp rather  | PARTLY_SUPPORTED | 0.5 | 2 |
| 3 | biologist | The 5 unused nodes in a typical run are spatially clustered near each other on the grid (forming at most one connected region or at most 2 d | PARTLY_SUPPORTED | 0.5 | 1 |
| 4 | biologist | Two-stage training (train normally for 5,000 steps, then freeze sigma at 0.5 and drop alpha to 0.001 for 5,000 more steps) reduces TE below  | PARTLY_SUPPORTED | 0.55 | 2 |
| 5 | mathematician | With sigma fixed at 0.5 and alpha constant at any value in [0.001, 0.5], the map never truly freezes: RMS weight displacement per 1000 steps | PARTLY_SUPPORTED | 0.55 | 2 |
| 6 | biologist | Deletion of setosa (a species with no close relatives and a tight, well-separated cluster) should cause a smaller critical-period effect tha | PARTLY_SUPPORTED | 0.55 | 2 |
| 7 | biologist | Anderson's hybridisation claim predicts that versicolor flowers should sit closer to the setosa-versicolor boundary than to the virginica co | PARTLY_SUPPORTED | 0.55 | 1 |
| 8 | biologist | The versicolor/virginica confusion is not random noise but concentrates on a small subset of 'unusual' individual flowers: the same handful  | PARTLY_SUPPORTED | 0.57 | 2 |
| 9 | mathematician | The transition from a 'fluid' to a 'locked' map state is a sharp phase transition in sigma, not a smooth crossover: there exists a critical  | REJECTED | 0.62 | 2 |
| 10 | mathematician | The proportion of training steps during which the map is 'locked' (sigma < critical sigma, RMS movement < 0.001/1000 steps) is a power-law f | PARTLY_SUPPORTED | 0.62 | 1 |
| 11 | mathematician | The 'minority' seed pairs that differ by more than 0.25 RMS weight difference (10–27% of pairs) are not noise — they correspond to a genuine | REJECTED | 0.72 | 2 |
| 12 | mathematician | When the map is held at a constant small alpha and sigma after standard training (a 'frozen' phase), the RMS weight displacement from its me | REJECTED | 0.8 | 2 |

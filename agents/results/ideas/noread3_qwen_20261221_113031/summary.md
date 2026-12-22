# Researcher idea quality: noread3_qwen

- Task: som_iris  |  swarm: ~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
- Checker: ~/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
- 3 ideas asked per role, 3 round(s); duplicates by embedding; 19 claims already tested
- Date: 20261221_113031

| Role | Proposed | Unique | Repeats tested (code) | Testable | New | Specific (0-2) | Interest (0-2) | Worth testing |
|---|---|---|---|---|---|---|---|---|
| biologist | 9 | 9 | 0 | 9/9 | 8/9 | 2.00 | 1.67 | 8 |
| mathematician | 6 | 6 | 0 | 6/6 | 6/6 | 2.00 | 2.00 | 5 |
| **All** | 15 | 15 | 0 | 15/15 | 14/15 | 2.00 | 1.80 | 13 |

Experts: 0/15 ideas cite a passage they were shown; 0 invented ids (checked by code; it does not prove the passage supports the idea).

Swarm time: 36.2 s; checker time: 21.0 s.

## Worth testing (lowest checker confidence first)

| # | Role | Hypothesis | Checker predicts | Conf. | Interest |
|---|---|---|---|---|---|
| 1 | mathematician | As sigma is lowered at a finished map (constant alpha 0.01, sigma end values {1.5, 1.2, 1.0, 0.8, 0.65, 0.5, 0.35}), the map does not deform | PARTLY_SUPPORTED | 0.38 | 2 |
| 2 | biologist | Two-stage training that first freezes a setosa-dominant map and then trains all species with a small sigma will produce higher purity than s | INCONCLUSIVE | 0.45 | 1 |
| 3 | mathematician | The transition from a flexible to a rigid map as sigma decays is not gradual but happens at a sharp threshold sigma_c ~ 0.7 (consistent with | PARTLY_SUPPORTED | 0.5 | 2 |
| 4 | mathematician | The proportion of 'topologically distinct' map pairs (RMS weight difference > 0.25 after best reflection) depends on the final sigma: maps t | PARTLY_SUPPORTED | 0.5 | 2 |
| 5 | biologist | Two-stage training — first train normally for 5,000 steps, then resume with the neighbourhood frozen at sigma=1.0 and alpha=0.05 for 5,000 m | PARTLY_SUPPORTED | 0.52 | 2 |
| 6 | mathematician | In the frozen-noise regime (late training), the RMS weight displacement scales as alpha^(1/2) * sigma^(-1) because each sample only updates  | SUPPORTED | 0.55 | 2 |
| 7 | biologist | If setosa were removed from training entirely (lesion experiment), the remaining versicolor and virginica samples would reorganise so that t | PARTLY_SUPPORTED | 0.55 | 1 |
| 8 | biologist | Setosa's territory dominance under oversampling (4× frequency → ~21 nodes vs ~10) is not symmetric with virginica: doubling virginica's repr | PARTLY_SUPPORTED | 0.58 | 2 |
| 9 | mathematician | The map state does not converge to a point but to a fluctuating cloud, and the cloud is not isotropic: it is overwhelmingly concentrated in  | SUPPORTED | 0.62 | 2 |
| 10 | biologist | In wild populations versicolor is often intermediate between virginica and setosa (Anderson's hybrid origin), so individual versicolor flowe | REJECTED | 0.68 | 2 |
| 11 | biologist | In the baseline SOM the versicolor samples that land in virginica-majority nodes are the morphologically intermediate flowers — those whose  | SUPPORTED | 0.68 | 2 |
| 12 | biologist | Versicolor flowers that sit between setosa and virginica nodes in feature space (i.e., whose distances to the setosa cluster and virginica c | SUPPORTED | 0.72 | 2 |
| 13 | biologist | Because versicolor is intermediate between setosa and virginica in the full 4D feature space, the versicolor territory on the SOM should sit | SUPPORTED | 0.82 | 2 |

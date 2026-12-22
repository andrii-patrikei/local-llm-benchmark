# Idea angles: read3_qwen_20261221_112755, noread3_qwen_20261221_113031

Similarity: embedding; an idea is an own angle if no other run has one closer than 0.8.

| run | ideas | own angles | own and worth testing | worth testing |
|---|---|---|---|---|
| read3_qwen_20261221_112755 | 19 | 2 | 2 | 15 |
| noread3_qwen_20261221_113031 | 15 | 0 | 0 | 13 |

## Overlap: share of the row's ideas that the column also had

| | read3_qwen_20261221_112755 | noread3_qwen_20261221_113031 |
|---|---|---|
| read3_qwen_20261221_112755 | - | 89% |
| noread3_qwen_20261221_113031 | 100% | - |

## Own angles of read3_qwen_20261221_112755

- **worth testing** (mathematician, nearest 0.758, interest 1): The final SOM configuration has a discrete set of stable attractors (topological variants related by reflections and folds), and the probability of landing in each attractor depends on the initial configuration's overlap with that attractor's basin. Starting from the PCA-init sheet (which has a specific chirality and ordering) versus random data-row init should produce a different distribution over attractors. Since PCA init was found to give identical per-seed results to data init at 10000 steps, we predict that the attractor structure is already fully determined by the training dynamics by step 3000, but that at shorter times (1000-2000 steps) PCA init lands in a narrower set of attractors (fewer distinct mirror/fold variants) because the sheet geometry biases which reflections are reachable.
  - predicts: Train for 1000, 1500, 2000 steps with init='data' vs init='pca' across 20 seeds each. After alignment of mirror images (best of 4 reflections), measure RMS weight difference between all seed pairs within each init condition. Prediction: at 1000 steps, the median RMS pairwise difference for PCA init is at least 25% lower than for data init (e.g., ~0.8 vs ~1.1), because the sheet geometry constrains which attractor each seed lands in. At 2000 steps the difference shrinks to <10% as training has converged. Wrong if: At 1000 steps, the median RMS pairwise difference between PCA-init seeds is the same as or larger than for data-init seeds (no narrowing of attractor set), or the difference persists unchanged at 2000 steps (initialization never loses influence on attractor choice).
- **worth testing** (mathematician, nearest 0.79, interest 2): The map trained on iris has multiple metastable topological states (different mirror-image or fold configurations) that are equally stable under training. The number of distinct stable states equals the number of symmetries of the data's intrinsic topology projected onto the rectangular grid. For iris (3 clusters, roughly a line in PC1-PC2 space), there should be exactly 2 dominant metastable states (the two reflections) with equal basin sizes, plus a small fraction (~10-20%) of seeds landing in a twisted or folded configuration.
  - predicts: Train 20 independent seeds at baseline. Align all maps to a reference by trying all 4 dihedral symmetries (identity, flip-row, flip-col, both) and pick the alignment minimizing RMS weight difference. Compute pairwise RMS distances after alignment. At least 16 of 20 seeds (80%±10%) should be in one basin (pairwise RMS < 0.3), and the remaining 4 (20%±10%) should be in a different basin (pairwise RMS > 0.5 between them). The two basins should be related by exactly one reflection (flip-row or flip-col), not a twist.

## Own angles of noread3_qwen_20261221_113031

- none

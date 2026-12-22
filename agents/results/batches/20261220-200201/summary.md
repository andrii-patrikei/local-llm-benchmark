# Batch 20261220-200201

Queue: `runs/ideas/own_angles.json`. 10 ideas, modes: nolib. Total 25.0 min.

| # | hypothesis | checker | nolib verdict | nolib searches | nolib review |
|---|---|---|---|---|---|
| 1 | The 5 unused nodes in the baseline 8x5 map are disproportionately located in the versicolo... | PARTLY_SUPPORTED | REJECTED | 0 | CORRECTIONS 2 (0 major) |
| 2 | A PCA initialisation that lies on the first two principal components should make the map m... | REJECTED | REJECTED | 0 | CORRECTIONS 2 (0 major) |
| 3 | Training for fewer steps (5,000) while maintaining the baseline decay schedules will achie... | SUPPORTED | SUPPORTED | 0 | OK |
| 4 | The 5 unused nodes are not scattered but cluster at the extreme virginica corner: if we re... | SUPPORTED | REJECTED | 0 | CORRECTIONS 4 (0 major) |
| 5 | Training on raw (unz-scored) iris data makes sepal length dominate the SOM because its var... | PARTLY_SUPPORTED | REJECTED | 0 | CORRECTIONS 3 (0 major) |
| 6 | The topological errors are not spread randomly across samples: the samples that get wrong ... | SUPPORTED | PARTLY_SUPPORTED | 0 | CORRECTIONS 2 (1 major) |
| 7 | Because iris is ordered by species, the random sample order (seed-dependent) determines wh... | INCONCLUSIVE | REJECTED | 0 | CORRECTIONS 2 (1 major) |
| 8 | The 5 unused nodes of the 40-node map are not uniformly distributed: they are concentrated... | SUPPORTED | REJECTED | 0 | CORRECTIONS 2 (0 major) |
| 9 | The SOM's final weight configuration depends mainly on the order in which the three specie... | REJECTED | REJECTED | 0 | OK |
| 10 | Recording the map at a single intermediate step (e.g., step 500) and evaluating it as a fi... | SUPPORTED | PARTLY_SUPPORTED | 0 | CORRECTIONS 1 (0 major) |

## Totals

| mode | runs | failed | searches (mean) | reviewer issues | major | corrected | checker surprised | mean min |
|---|---|---|---|---|---|---|---|---|
| nolib | 10 | 0 | 0.0 | 18 | 2 | 2 | 7/10 | 2.5 |

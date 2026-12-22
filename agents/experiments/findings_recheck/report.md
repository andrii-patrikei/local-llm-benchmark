# Findings rechecked with 1,000 seeds

| Finding (first seeds) | Recheck |
|---|---|
| TE ranges from 0 to about 0.047, mean about 0.016 | 0 to 0.060, mean 0.0169; exactly 0 in 20% of seeds |
| The start is forgotten: init normal or uniform give the same QE and TE per seed | normal: same weights in 25.8% of seeds; same QE for normal 100.0%, uniform 100.0% |
| Final sigma 1.0: TE 0.016 -> 0.002, QE 0.37 -> 0.48 (30) | TE 0.0169 -> 0.0019, QE 0.3718 -> 0.4771 |
| 10x4 instead of 8x5: no consistent TE difference (30) | TE 0.0169 -> 0.0127: -0.0043 (standard error 0.0005); QE +0.0028 (standard error 0.0002) |
| Nodes used 34 to 37, unrelated to TE (60) | 33 to 37; correlation with TE +0.00, with purity +0.26 |
| Starting sigma 5.0: TE unchanged, QE +0.011, no purity cost (20 to 40) | TE -0.0031 (standard error 0.0006); QE +0.0121 (standard error 0.0002); purity +0.0026 (standard error 0.0004) |
| Versicolor forms one connected region with starting sigma 5.0 in 20/20 seeds | sides only: 99.7% of seeds (sigma 3.0: 99.5%); with diagonals: 99.9% (sigma 3.0: 99.6%) |
| Final sigma 1.5: TE near 0, QE +0.20 (25) | TE 0.0001, QE +0.1949 (standard error 0.0002), purity -0.0138 (standard error 0.0004) |
| QE for 500 / 2,000 / 5,000 / 10,000 / 20,000 steps: 0.51 / 0.43 / 0.40 / 0.37 / 0.35; TE 0.005 to 0.026 (20) | QE 0.5057 / 0.4325 / 0.3949 / 0.3718 / 0.3539; TE 0.0038 / 0.0061 / 0.0112 / 0.0169 / 0.0217 |
| Final alpha 0.1: QE 0.372 -> 0.332, TE 0.017 -> 0.033, purity does not change reliably (40) | QE 0.3718 -> 0.3311, TE 0.0169 -> 0.0326, purity +0.0032 (standard error 0.0004) |
| 232 of 233 mismatches are versicolor/virginica, two thirds of them virginica; the exception is setosa 41 (40) | 5,523 of 5,532 (99.84%); 68% are virginica; flowers in the exceptions: [41] |
| Empty nodes: 24% on the rim, never a corner (100) | 24% on the rim; 0 of 4,840 empty nodes are corners |
| Empty nodes form at most 2 patches in 17 of 20 seeds | 86% of seeds (diagonals count as touching) |
| Petal length follows the long side: |r| 0.96 with the row, 0.12 with the column (60) | 0.96 and 0.06; the row is stronger in 100.0% of seeds |
| A species shown 4 times as often wins about twice as many nodes (setosa 10 -> 21, 10 seeds) | 10.1 -> 20.7 (300 seeds) |

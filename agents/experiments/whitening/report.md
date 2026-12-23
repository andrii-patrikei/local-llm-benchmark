# Whitening: features that do not repeat each other

Share of segments of unseen children that get the right one of 7 tasks, mean of the five feature sets.

## Dev: 54 children, 9 folds, seeds that the loop has never used

| Method | Scale | Plain | Whitened | Difference |
|---|---|---|---|---|
| Classical map, article's reading | all children | 0.726 | 0.718 | -0.8 |
| Classical map, article's reading | **the child itself** | 0.918 | 0.871 | -4.7 |
| Robust map, article's reading | all children | 0.810 | 0.723 | -8.7 |
| Robust map, article's reading | **the child itself** | 0.912 | 0.887 | -2.5 |
| Robust map, read through its links | all children | 0.853 | 0.843 | -1.0 |
| Robust map, read through its links | **the child itself** | 0.934 | 0.934 | -0.0 |
| Ten short maps vote | all children | 0.884 | 0.889 | +0.4 |
| Ten short maps vote | **the child itself** | 0.948 | 0.964 | +1.6 |
| No map: k-means | all children | 0.814 | 0.844 | +3.1 |
| No map: k-means | **the child itself** | 0.930 | 0.937 | +0.6 |
| No map: spectral clustering | all children | 0.878 | 0.814 | -6.4 |
| No map: spectral clustering | **the child itself** | 0.944 | 0.911 | -3.3 |
| Best program of the loop | **the child itself** | 0.969 | | |
| With labels: LDA | **the child itself** | 0.977 | | |

## Locked: trained on 54 children, tested on 27 that were set aside first (look 5)

| Method, every child on its own scale | rqa | autocorr | spectr | mix | tsfresh | Mean |
|---|---|---|---|---|---|---|
| Classical map, article's reading | 0.710 | 0.919 | 0.994 | 0.986 | 0.968 | **0.916** |
| Ten short maps vote | 0.771 | 0.969 | 0.998 | 0.996 | 1.000 | **0.947** |
| Ten short maps vote, whitened | 0.857 | 0.949 | 0.984 | 0.985 | 1.000 | **0.955** |
| Best program of the loop | 0.876 | 0.956 | 0.986 | 0.990 | 1.000 | **0.962** |
| With labels: LDA | 0.917 | 0.968 | 0.995 | 0.995 | 0.995 | **0.974** |

| Child by child | Difference | 95% interval over children | Better / worse / equal | p |
|---|---|---|---|---|
| Whitened against plain, ten short maps vote (main comparison) | +0.8 points | +0.1 to +1.6 | 19 / 7 / 1 | 0.048 |
| Best program of the loop against ten short maps, plain | +1.5 points | +0.6 to +2.4 | 21 / 6 / 0 | 0.0028 |
| Best program of the loop against ten short maps, whitened | +0.7 points | +0.1 to +1.2 | 16 / 6 / 5 | 0.025 |

p: sign-flip test over the 27 children.

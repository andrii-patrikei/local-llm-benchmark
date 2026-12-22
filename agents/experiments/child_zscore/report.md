# Compare every child with itself

Share of segments of unseen children that get the right one of 7 tasks. "All children": every feature scaled over all
children, as in the article. "Itself": scaled over the child's own recordings. Nothing else is different.

## Dev: 54 children, 9 folds (found here)

| Method | All children | **Itself** | Difference | rqa | autocorr | spectr | mix | tsfresh |
|---|---|---|---|---|---|---|---|---|
| Classical map, article's reading | 0.740 | **0.919** | +17.9 | 0.39 to 0.73 | 0.70 to 0.92 | 0.79 to 0.98 | 0.89 to 0.98 | 0.92 to 0.98 |
| Robust map, article's reading | 0.809 | **0.911** | +10.1 | 0.39 to 0.68 | 0.82 to 0.91 | 0.97 to 0.99 | 0.95 to 0.98 | 0.92 to 0.99 |
| Robust map, read through its links | 0.855 | **0.935** | +8.1 | 0.55 to 0.77 | 0.85 to 0.95 | 0.98 to 0.99 | 0.96 to 0.99 | 0.94 to 0.98 |
| Ten short maps vote | 0.885 | **0.947** | +6.2 | 0.60 to 0.80 | 0.90 to 0.96 | 0.98 to 0.99 | 0.97 to 0.99 | 0.97 to 1.00 |
| No map: k-means | 0.816 | **0.929** | +11.2 | 0.45 to 0.75 | 0.78 to 0.95 | 0.96 to 0.98 | 0.94 to 0.98 | 0.96 to 0.98 |
| No map: spectral clustering | 0.878 | **0.942** | +6.3 | 0.62 to 0.79 | 0.87 to 0.95 | 0.98 to 0.99 | 0.96 to 0.99 | 0.96 to 0.99 |
| With labels: LDA | 0.950 | **0.977** | +2.7 | 0.89 to 0.94 | 0.94 to 0.97 | 0.98 to 0.99 | 0.97 to 0.99 | 0.97 to 0.99 |

## Locked: trained on 54 children, tested on 27 that were set aside first

| Method | All children | **Itself** | Difference | rqa | autocorr | spectr | mix | tsfresh |
|---|---|---|---|---|---|---|---|---|
| Classical map, article's reading | 0.721 | **0.916** | +19.4 | 0.39 to 0.71 | 0.64 to 0.92 | 0.79 to 0.99 | 0.88 to 0.99 | 0.91 to 0.97 |
| Robust map, article's reading | 0.807 | **0.901** | +9.4 | 0.38 to 0.64 | 0.78 to 0.90 | 0.98 to 0.99 | 0.96 to 0.99 | 0.94 to 0.99 |
| Robust map, read through its links | 0.845 | **0.933** | +8.8 | 0.52 to 0.75 | 0.79 to 0.95 | 0.98 to 0.98 | 0.96 to 0.99 | 0.97 to 0.99 |
| Ten short maps vote | 0.869 | **0.947** | +7.7 | 0.59 to 0.77 | 0.84 to 0.97 | 0.98 to 1.00 | 0.96 to 1.00 | 0.97 to 1.00 |
| No map: k-means | 0.810 | **0.918** | +10.8 | 0.43 to 0.72 | 0.78 to 0.93 | 0.95 to 0.99 | 0.94 to 0.97 | 0.95 to 0.98 |
| No map: spectral clustering | 0.868 | **0.947** | +7.9 | 0.60 to 0.79 | 0.83 to 0.96 | 0.98 to 1.00 | 0.97 to 0.99 | 0.96 to 1.00 |
| With labels: LDA | 0.944 | **0.974** | +3.1 | 0.85 to 0.92 | 0.94 to 0.97 | 0.99 to 1.00 | 0.96 to 1.00 | 0.98 to 1.00 |

## The protocol of movement_classification_v2026: all 81 children, 9 folds (includes the dev children)

| Method | All children | **Itself** | Difference | rqa | autocorr | spectr | mix | tsfresh |
|---|---|---|---|---|---|---|---|---|
| Classical map, article's reading | 0.734 | **0.924** | +19.0 | 0.36 to 0.72 | 0.74 to 0.94 | 0.78 to 0.99 | 0.87 to 0.98 | 0.92 to 0.98 |
| Robust map, article's reading | 0.816 | **0.918** | +10.1 | 0.37 to 0.67 | 0.84 to 0.95 | 0.96 to 0.99 | 0.96 to 0.99 | 0.95 to 0.99 |
| Robust map, read through its links | 0.866 | **0.938** | +7.1 | 0.55 to 0.75 | 0.87 to 0.96 | 0.98 to 0.99 | 0.97 to 0.99 | 0.96 to 0.99 |
| Ten short maps vote | 0.881 | **0.951** | +7.0 | 0.59 to 0.80 | 0.88 to 0.97 | 0.99 to 0.99 | 0.98 to 1.00 | 0.97 to 1.00 |
| No map: k-means | 0.822 | **0.922** | +10.0 | 0.44 to 0.72 | 0.81 to 0.94 | 0.96 to 0.99 | 0.95 to 0.98 | 0.95 to 0.99 |
| No map: spectral clustering | 0.871 | **0.940** | +6.9 | 0.58 to 0.76 | 0.86 to 0.96 | 0.98 to 0.99 | 0.97 to 0.99 | 0.96 to 0.99 |
| With labels: LDA | 0.951 | **0.978** | +2.7 | 0.88 to 0.94 | 0.94 to 0.97 | 0.98 to 0.99 | 0.97 to 0.99 | 0.97 to 1.00 |

### Child by child on the locked children

| Itself against all children | Difference | 95% interval over children | Better / worse / equal | p |
|---|---|---|---|---|
| Ten short maps vote (main comparison) | +7.7 points | +5.8 to +9.8 | 26 / 1 / 0 | 1e-05 |
| Classical map, article's reading | +19.4 points | +17.9 to +21.1 | 27 / 0 / 0 | 1e-05 |
| Robust map, article's reading | +9.4 points | +8.2 to +10.6 | 27 / 0 / 0 | 1e-05 |
| No map: k-means | +10.8 points | +8.8 to +12.8 | 27 / 0 / 0 | 1e-05 |

p: sign-flip test over the 27 children.

## Is it a trick of the test?

Every child did the whole set of 8 recordings, so its own mean always holds all tasks. Here the test children lose
recordings at random (54 children, 9 folds). The training children keep all.

| Recordings left | Classical map | Ten short maps vote |
|---|---|---|
| 8 of 8 | 0.917 | 0.948 |
| 7 of 8 | 0.905 | 0.930 |
| 6 of 8 | 0.892 | 0.917 |
| 5 of 8 | 0.872 | 0.895 |
| 4 of 8 | 0.806 | 0.823 |
| 3 of 8 | 0.695 | 0.720 |
| 8 of 8, scaled over all children | 0.740 | 0.885 |

The R code of the article gives the same result: 0.734 and 0.925 for the classical map ([check.R](check.R), [output](check_R.txt)).

Caveats: the 27 features of each set were chosen with labels (XGBoost, all 81 children), so all accuracies are somewhat
optimistic; the comparison stays fair. Scaling every person separately is a known step in activity recognition. New is only
how much it changes here.

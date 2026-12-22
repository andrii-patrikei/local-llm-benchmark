# Reading groups from a map: movement data of Patrikei et al. (2026)

Share of segments of unseen children that get the right one of 7 tasks. No method sees a label.

## Dev: 54 children, 9 folds (methods were chosen here)

| Method | rqa | autocorr | spectr | mix | tsfresh | **Mean** | sd over seeds |
|---|---|---|---|---|---|---|---|
| Classical map, article's reading | 0.390 | 0.703 | 0.794 | 0.894 | 0.917 | **0.740** | 0.009 |
| Robust map, article's reading | 0.391 | 0.822 | 0.966 | 0.951 | 0.916 | **0.809** | 0.008 |
| **Robust map, read through its links** | 0.547 | 0.847 | 0.976 | 0.963 | 0.940 | **0.855** | 0.007 |
| **Ten short maps vote** | 0.601 | 0.898 | 0.983 | 0.975 | 0.968 | **0.885** | 0.002 |
| No map: k-means | 0.446 | 0.785 | 0.956 | 0.938 | 0.957 | **0.816** | 0.006 |
| No map: spectral clustering | 0.619 | 0.869 | 0.976 | 0.961 | 0.965 | **0.878** | 0.004 |

## Locked: trained on 54 children, tested on 27 that were set aside first

| Method | rqa | autocorr | spectr | mix | tsfresh | **Mean** | sd over seeds |
|---|---|---|---|---|---|---|---|
| Classical map, article's reading | 0.382 | 0.659 | 0.792 | 0.892 | 0.925 | **0.730** | 0.029 |
| Robust map, article's reading | 0.370 | 0.794 | 0.971 | 0.955 | 0.930 | **0.804** | 0.015 |
| **Robust map, read through its links** | 0.528 | 0.803 | 0.981 | 0.958 | 0.959 | **0.846** | 0.016 |
| **Ten short maps vote** | 0.591 | 0.839 | 0.986 | 0.960 | 0.969 | **0.869** | 0.004 |
| No map: k-means | 0.440 | 0.776 | 0.961 | 0.931 | 0.942 | **0.810** | 0.016 |
| No map: spectral clustering | 0.601 | 0.833 | 0.977 | 0.972 | 0.958 | **0.868** | 0.001 |

## The protocol of movement_classification_v2026: all 81 children, 9 folds (includes the dev children)

| Method | rqa | autocorr | spectr | mix | tsfresh | **Mean** | sd over seeds |
|---|---|---|---|---|---|---|---|
| Classical map, article's reading | 0.359 | 0.736 | 0.783 | 0.871 | 0.923 | **0.734** | 0.006 |
| Robust map, article's reading | 0.371 | 0.838 | 0.962 | 0.964 | 0.946 | **0.816** | 0.007 |
| **Robust map, read through its links** | 0.555 | 0.865 | 0.977 | 0.974 | 0.960 | **0.866** | 0.004 |
| **Ten short maps vote** | 0.589 | 0.883 | 0.985 | 0.976 | 0.974 | **0.881** | 0.003 |
| No map: k-means | 0.439 | 0.805 | 0.964 | 0.948 | 0.954 | **0.822** | 0.003 |
| No map: spectral clustering | 0.579 | 0.864 | 0.981 | 0.965 | 0.965 | **0.871** | 0.001 |

### Child by child on the locked children

| Comparison | Difference | 95% interval over children | Better / worse / equal | p |
|---|---|---|---|---|
| robust_links against robust_map (main comparison) | +4.2 points | +3.4 to +5.0 | 26 / 1 / 0 | 1e-05 |
| vote_links against robust_map | +6.5 points | +5.4 to +7.6 | 26 / 1 / 0 | 1e-05 |
| vote_links against kmeans_7 | +5.9 points | +4.6 to +7.1 | 26 / 1 / 0 | 1e-05 |
| vote_links against spectral_7 | +0.1 points | -1.2 to +1.3 | 14 / 12 / 1 | 0.93 |
| robust_map against kmeans_7 | -0.6 points | -1.8 to +0.7 | 9 / 18 / 0 | 0.37 |
| robust_map against classical_map | +7.4 points | +6.4 to +8.4 | 27 / 0 / 0 | 1e-05 |

p: sign-flip test over the 27 children. Caveat for every number: the article chose the 27 features of each set with
XGBoost on all 81 children, so all accuracies are somewhat optimistic; the comparison between methods stays fair.

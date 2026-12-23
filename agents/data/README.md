# Data

| File | What | Source |
|---|---|---|
| `iris.csv` | 150 iris flowers, 4 measurements, 3 species | Fisher 1936, Anderson 1935 |
| `movement_dev.npz` | 432 recordings of 54 children: 27 features in five versions (`X_rqa`, `X_autocorr`, `X_spectr`, `X_mix`, `X_tsfresh`), task 1 to 7 (`y`), code of the child (`child`) | The feature tables of [Patrikei et al. 2026](https://doi.org/10.5507/ag.2026.004), taken from [movement_classification_v2026](https://github.com/andrii-patrikei/movement_classification_v2026) |
| `movement_locked.npz` | The same for the other 27 children | same |

The locked children are the first 27 when the codes are sorted by `sha256("locked-v1:" + code)`.
They were chosen before any new method was tried, and they are only for a final check
(`step10_improve.py --final`). The agents never get this file.

For the training of a small model ([lora](../lora/README.md)), never for its exam. All three are classic
teaching data from the UCI Machine Learning Repository (CC BY 4.0), taken from scikit-learn:

| File | What | Source |
|---|---|---|
| `wine.csv` | 178 wines of three grape varieties, 13 chemical measurements | Aeberhard & Forina 1991, [Wine](https://doi.org/10.24432/C5PC7J) |
| `cells.csv` | 569 samples of breast tumours, 30 measurements of the cell nuclei, malignant or benign | Wolberg, Mangasarian, Street & Street 1993, [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B) |
| `digits.csv` | 600 images of handwritten digits, 8 x 8 pixels, the first 60 of every digit | Alpaydin & Kaynak 1998, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) |

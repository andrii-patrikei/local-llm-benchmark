# A forecast of forgetting with no fitted number

Share of a class's own nodes that it still has after a period without it: measured against
`forecast()` (the averaged update rule, see `meanfield.py`). R2 is against the line forecast = measured.

| Conditions | n | R2 | Typical error |
|---|---|---|---|
| **All with alpha up to 0.05** | 359 | 0.993 | 0.029 |
| conditions of pull_rule.py | 155 | 0.997 | 0.018 |
| critical period, lesion during training | 60 | 0.986 | 0.044 |
| critical period, finished map | 84 | 0.988 | 0.037 |
| new random conditions, forecast saved first | 60 | 0.996 | 0.020 |
| All with alpha above 0.05 (jitter is not small any more) | 166 | 0.694 | 0.104 |

For comparison: half of the seeds against the other half, both measured: R2 0.997, typical difference 0.018 (307 conditions).

By data set (alpha up to 0.05):

| Data | n | R2 | Typical error |
|---|---|---|---|
| blobs | 32 | 0.996 | 0.019 |
| breast_cancer | 76 | 0.995 | 0.024 |
| digits | 52 | 0.968 | 0.056 |
| iris | 106 | 0.998 | 0.013 |
| wine | 93 | 0.994 | 0.027 |

By size of alpha:

| alpha | n | R2 | Typical error | Forecast minus measured |
|---|---|---|---|---|
| 0 to 0.005 | 83 | 0.999 | 0.008 | +0.002 |
| 0.005 to 0.02 | 166 | 0.993 | 0.028 | +0.013 |
| 0.02 to 0.05 | 110 | 0.984 | 0.039 | +0.025 |
| 0.05 to 0.1 | 71 | 0.917 | 0.068 | +0.040 |
| 0.1 to 0.2 | 77 | 0.489 | 0.095 | +0.052 |
| 0.2 to 1 | 18 | -2.859 | 0.208 | +0.107 |

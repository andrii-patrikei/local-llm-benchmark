# Logistic map: MPFR accuracy and speed benchmark (C++)

## What I ran
The logistic map x(n+1) = 4x(1-x), starting at x(0) = 0.1, for 400 steps.

**Environment:** g++ 13.3.0, MPFR 4.2.1 (`/usr/include/mpfr.h`), python3 with matplotlib 3.11.2 and plotly 7.2.0, 2 CPU cores. `mpreal.h` is not installed, so I used the plain MPFR C API. I did not install anything.

**Compile command:** `g++ -std=c++17 -O2 -Wall -Wextra bench.cpp -o bench -lmpfr -lgmp`. It compiles with no warnings (I fixed two misleading-indentation warnings).

**How each step is computed in MPFR:** `mpfr_ui_sub` (t = 1 - x), then `mpfr_mul` (x = x * t), then `mpfr_mul_2ui` (x * 4, which is exact). Everything uses MPFR_RNDN. x(0) comes from `mpfr_set_str("0.1")` at the target precision. Scratch variables are created once and reused, so nothing is allocated inside the loop.

**How errors are measured:** each value is copied exactly into a 2048-bit variable, the 2048-bit reference is subtracted, and the absolute difference is converted to a double. The reference is printed with `mpfr_fprintf("%.59Re")`, which gives 60 significant digits.

## Accuracy: first step where |error| > 1e-6
| bits | first bad step | you expected |
|---|---|---|
| 53 (double) | 36 | about 50 |
| 128 | 115 | about 125 |
| 256 | 241 | about 250 |

These are about 15 steps earlier than your rough "p bits last about p steps" guess. That is what the error-doubling idea predicts:
- The starting error is about 2^-p.
- It has to grow to 1e-6, which is about 2^-20.
- So it should cross the threshold after about p - 20 steps: 33, 108 and 236.

The measured numbers are a little above that. The plot shows each error growing as a straight line on a log scale until it saturates at about 1.

## Speed
Speed results:

| bits | N | seconds | ns/step |
|---|---|---|---|
| 53 (double) | 3.8e8 | 1.47 | 3.9 |
| 128 | 1.8e7 | 1.51 | 84 |
| 256 | 1.6e7 | 1.52 | 95 |

N started at 1e6 and was scaled up automatically until a run took at least 1 second. MPFR is about 20 to 25 times slower than double. Going from 128 to 256 bits costs only about 13% more, because the fixed overhead of each MPFR call is larger than the cost of the extra limbs.

## Files (all in ./opus_low)
- `bench.cpp`: the benchmark source. `bench`: the compiled program. `run.log`: its console output.
- `reference.csv`: columns `step,x`, steps 0 to 400.
- `errors.csv`: 1203 rows. If an error were exactly 0 it would be written as NA, but none were.
- `accuracy.csv` and `speed.csv`: in the formats you specified, with language set to "C++".
- `plot.py` makes `precision.html` (interactive, works offline) and `precision.png` (600x310 px; I checked it visually).

## Docs I used
- I checked the installed `/usr/include/mpfr.h` for the function declarations and the version.
- The MPFR 4.2.1 manual (mpfr.org/mpfr-current/mpfr.html) covers `mpfr_set_str`, `mpfr_ui_sub`, `mpfr_mul_2ui` and `mpfr_fprintf` with `%R`. I used these from memory and did not re-fetch the manual in this run.

## Not tested
- I did not open the Plotly HTML in a browser, so the hover text and the log-scale bar axis are not visually checked.
- Each timing was run only once, on a shared 2-core machine. Expect about ±10% noise, and I used no repeats or medians.
- I did not check the reference against a second independent tool, such as Python mpmath. I only checked by hand that x(1) = 0.36 and x(2) = 0.9216 are exact.
- I did not look at how sensitive the double result is to compiler flags such as -ffast-math or FMA contraction (the default build was used).

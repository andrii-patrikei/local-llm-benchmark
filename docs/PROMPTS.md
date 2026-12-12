# Test prompts

[Back to README](../README.md)

All prompts were sent as the first message of a fresh chat. Texts below are verbatim unless noted.

- [SOM v1 (C++)](#som-v1-c)
- [SOM v2 (Python, R, Julia)](#som-v2)
- [Plotly SOM](#plotly-som-interactive)
- [Mandelbrot](#mandelbrot)
- [High precision (MPFR)](#high-precision-mpfr-logistic-map)

---

## SOM v1 (C++)

The first SOM prompt. The R, Julia and Python v1 runs used the same task with the language-specific lines adapted (for example the compile step).

```
Write a Self-Organizing Map in C++ (single file, standard library only) and prove it works.

1. Data: read iris.csv (export it from R first with write.csv). Z-score the 4 features.
2. SOM: 8 x 5 grid, weights initialised from random data rows,
   10,000 steps with ONE random sample per step, Gaussian neighbourhood
   exp(-d2 / (2 sigma^2)), exponential decay alpha 0.5 -> 0.01, sigma 3.0 -> 0.5.
3. Check `g++ --version` first. Compile with: g++ -O2 -std=c++17 -Wall -Wextra.
   Fix every warning.
4. Reference check: also write a simple, obviously-correct version of the BMU search
   and the update step, and confirm both versions give the same results on a few steps.
5. Print: quantisation error, topographic error (8 neighbours), nodes used out of 40,
   purity against species.
6. Save node_assignments.csv and som_weights.csv (print the column names),
   then plot with R: U-matrix, samples on the grid, one component plane
   (print which column you plot). Open the PNG with view_image and describe it.
7. Look up any C++ function you are unsure of with zim_query in DevDocs C++.
8. List what you did not test.
```

Known weakness found in testing: "exponential decay alpha 0.5 -> 0.01, sigma 3.0 -> 0.5" was read twice as "only alpha decays exponentially".

---

## SOM v2

v2 adds explicit plot requirements, after v1 runs produced hidden counts, one-feature U-matrices and mismatched axes.

### Python

```
Write a Self-Organizing Map in Python (single file, NumPy only for the SOM) and prove it works.

1. Data: read iris.csv (export it from R first with write.csv). Z-score the 4 features.
2. SOM: 8 x 5 grid, weights initialised from random data rows,
   10,000 steps with ONE random sample per step, Gaussian neighbourhood
   exp(-d2 / (2 sigma^2)), exponential decay alpha 0.5 -> 0.01, sigma 3.0 -> 0.5.
   Use numpy.random.default_rng with a fixed seed.
3. Check the environment first: python --version, numpy and matplotlib versions.
   If something is missing, tell me instead of installing it.
4. Reference check: also write a simple, obviously-correct version of the BMU search
   and the update step (plain Python loops), and confirm both versions give the same
   results on a few steps (same start, same sample order).
5. Print: quantisation error, topographic error (8 neighbours), nodes used out of 40,
   purity against species.
6. Save node_assignments.csv and som_weights.csv (print the column names),
   then plot with matplotlib: U-matrix (all 4 features), samples on the grid
   (with jitter, different colour AND marker per species), one component plane
   (print which column you plot). Use the same grid orientation and axis numbering
   in all plots. Open the PNG with view_image and describe it.
7. Look up any function you are unsure of with zim_query in DevDocs Python, and cite the page.
8. List what you did not test.
```

### R

```
Write a Self-Organizing Map in R (single script, base R only, no SOM packages) and prove it works.

1. Data: export iris with write.csv(iris, "iris.csv", row.names = FALSE), then read it back.
   Z-score the 4 features.
2. SOM: 8 x 5 grid, weights initialised from random data rows,
   10,000 steps with ONE random sample per step, Gaussian neighbourhood
   exp(-d2 / (2 sigma^2)), exponential decay alpha 0.5 -> 0.01, sigma 3.0 -> 0.5.
   Use set.seed() with a fixed seed.
3. Check the environment first: R version and any packages you use.
   If something is missing, tell me instead of installing it.
4. Reference check: write a fast version (vectorised over nodes) and a simple,
   obviously-correct version (plain for-loops) of the BMU search and the update step.
   Confirm both give the same results on a few hundred steps (same start, same sample order).
5. Print: quantisation error, topographic error (8 neighbours, using best and
   second-best BMU), nodes used out of 40, purity against species.
6. Save node_assignments.csv and som_weights.csv (print the column names),
   then plot to one or more PNGs: U-matrix (all 4 features), samples on the grid
   (with jitter, different colour AND marker per species), one component plane
   (print which column you plot). Use the same grid orientation and axis numbering
   in all plots. Open the PNG with view_image and describe it.
7. Look up any function you are unsure of with zim_query in DevDocs R, and cite the page.
8. List what you did not test.
```

### Julia

```
Write a Self-Organizing Map in Julia (single script, no SOM packages) and prove it works.

1. Data: export iris with R: write.csv(iris, "iris.csv", row.names = FALSE),
   then read it in Julia. Z-score the 4 features.
2. SOM: 8 x 5 grid, weights initialised from random data rows,
   10,000 steps with ONE random sample per step, Gaussian neighbourhood
   exp(-d2 / (2 sigma^2)), exponential decay alpha 0.5 -> 0.01, sigma 3.0 -> 0.5.
   Use a fixed random seed. Put the code in functions (no work in global scope).
3. Check the environment first: julia --version and which packages are installed.
   If something is missing, tell me instead of installing it.
4. Reference check: write a fast version and a simple, obviously-correct version
   (plain loops) of the BMU search and the update step. Confirm both give the same
   results on a few hundred steps (same start, same sample order).
5. Print: quantisation error, topographic error (8 neighbours, using best and
   second-best BMU), nodes used out of 40, purity against species, and the run time.
6. Save node_assignments.csv and som_weights.csv (print the column names),
   then plot: U-matrix (all 4 features), samples on the grid (with jitter,
   different colour AND marker per species), one component plane (print which
   column you plot). Use the same grid orientation and axis numbering in all plots.
   Plot in Julia if a plotting package is installed; otherwise plot the CSVs with
   Python matplotlib. Open the PNG with view_image and describe it.
7. Look up any function you are unsure of with zim_query in DevDocs, and cite the page.
8. List what you did not test.
```

---

## Plotly SOM (interactive)

```
Write a Self-Organizing Map in Python (NumPy only for the SOM, no SOM packages) and make interactive plots.

1. Data: export iris with R: write.csv(iris, "iris.csv", row.names = FALSE). Z-score the 4 features.
2. SOM: 8 x 5 grid, weights initialised from random data rows, 10,000 steps with ONE random
   sample per step, Gaussian neighbourhood exp(-d2 / (2 sigma^2)). Both alpha (0.5 -> 0.01)
   and sigma (3.0 -> 0.5) decay exponentially. Update: W += alpha * h * (x - W).
   Use numpy.random.default_rng with a fixed seed.
3. Reference check: a fast version and a simple plain-loop version of the BMU search and
   update must give the same results on a few hundred steps (same start, same sample order).
4. Print: quantisation error, topographic error (best vs second-best BMU, 8 neighbours),
   nodes used out of 40, purity against species.
5. Save node_assignments.csv (one row per sample) and som_weights.csv (one row per node);
   print the column names.
6. Interactive plots with plotly, saved as ONE offline HTML file som_interactive.html
   (all panels in one page, include_plotlyjs=True):
   - U-matrix heatmap (all 4 features); hover shows node row/col, U value, sample count,
     majority species.
   - Samples on the grid with jitter, colour AND marker per species; hover shows sample id,
     species, node and distance to BMU.
   - Component planes for all 4 features, switchable with a dropdown or buttons.
   - Same grid orientation and axis numbering in every panel; legends outside the data.
7. Also save a static matplotlib PNG of the same three views (at most ~600 px wide) and
   check it with view_image. Check the HTML exists, embeds plotly.js, and contains all
   panels (inspect the file; you cannot view it).
8. Look up any function you are unsure of with zim_query, and cite the page.
9. List what you did not test.
```

Bugs found in review that the model could not see: hover "sample count" summed the whole grid row, and the weights CSV node coordinates were shifted by one.

---

## Mandelbrot

The same text was used for each language (only the first word changed).

```
In R, compute the Mandelbrot set on the region x in [-2, 0.5], y in [-1.25, 1.25]
with a 2000 x 2000 grid and max 1000 iterations.

Memory rules (RAM is shared with a large AI model, keep peak memory under 1 GB):
- Never create full 2000 x 2000 arrays of complex or floating-point numbers.
- Process the image one block of rows at a time (for example 50 rows). Only the
  current block's working arrays may exist at once.
- Store the result as a 2000 x 2000 array of 16-bit integer iteration counts (8 MB).
- If you use threads, each thread works on its own row block; do not copy the image per thread.
- Start the run with ulimit -v 3000000 && so the script fails instead of crashing the system
Steps:
1. Test on a 400 x 400 grid first. Check the area estimate is roughly right.
2. Run the full 2000 x 2000 grid.
   - Estimate the set's area: (points that never escape / total points) * area of the region.
   - Save a 2000 x 2000 PNG colored by escape iteration.
   - Report run time and peak memory (run with /usr/bin/time -v, print "Maximum resident set size").
3. Make it faster (vectorise per row block / threads / better loops), keeping the memory rules.
   Report the new time and peak memory.
4. Check: the true area is about 1.5066; your estimate should be within about 0.01.
5. List what you did not test.
```

---

## High precision (MPFR): logistic map

Split into one message per language to keep each step measurable.

### C++

```
Benchmark high-precision arithmetic in C++ with MPFR: accuracy and speed.
(R and Python will be added later in this chat, so use the file formats below exactly.)

Task: the logistic map x(n+1) = 4 * x(n) * (1 - x(n)), x(0) = 0.1, for 400 steps.
Errors double each step, so p-bit precision should stay accurate for roughly p steps.

1. Check the environment: g++ --version, MPFR headers (mpfr.h; mpreal.h if present),
   python3 with matplotlib and plotly. If something is missing, tell me instead of
   installing it, and skip only that part.
2. Reference: compute the 400 steps at 2048 bits with MPFR. Save reference.csv with
   columns step,x (x as a decimal string with 60 significant digits).
3. Accuracy in C++: run the 400 steps with
   - double (53 bits)
   - MPFR at 128 bits
   - MPFR at 256 bits
   IMPORTANT: create x(0) = 0.1 from the STRING "0.1" at the target precision
   (mpfr_set_str), never from a double. Use round-to-nearest (MPFR_RNDN) everywhere.
   For each run report the first step where |x(n) - reference(n)| > 1e-6.
   Expected: about 50 for double, about 125 for 128 bits, about 250 for 256 bits.
4. Speed in C++: time the map for N steps at 53 (double), 128 and 256 bits.
   Choose N so each timed run takes 1 to 30 seconds (start with N = 1e6, then scale).
   Avoid allocating MPFR variables inside the loop (init once, reuse).
   Report nanoseconds per step. Compile with -O2 -Wall -Wextra, fix all warnings,
   and report the exact compile command.
5. Save results (append-friendly, one header line):
   - errors.csv:   language,bits,step,log10_abs_err   (all 400 steps, each run)
   - accuracy.csv: language,bits,first_bad_step
   - speed.csv:    language,bits,N,seconds,ns_per_step
   Use language = "C++".
6. Plots with Python:
   - Interactive Plotly HTML precision.html (offline, include_plotlyjs=True):
     (a) log10 |error| vs step, one line per precision, hover shows bits, step, error;
     (b) bar chart of ns/step per precision (log scale).
   - A static matplotlib PNG of the same two plots (at most ~600 px wide);
     check it with view_image.
7. Look up any MPFR function you are unsure of with zim_query or the installed docs,
   and cite what you used.
8. List what you did not test. Stop after this and report.
```

Note: the "expected" values in this prompt were my rough estimate and were wrong. The correct values are 36 / 115 / 241 (the C++ run reported 242 because of a precision bug in its own code; see README). The R and Python prompts use corrected values.

### R

```
Benchmark high-precision arithmetic in R with Rmpfr: accuracy and speed.
(This continues a C++ benchmark; use the file formats below exactly, and add rows
with language = "R" to the CSV files if they already exist, otherwise create them.)

Task: the logistic map x(n+1) = 4 * x(n) * (1 - x(n)), x(0) = 0.1, for 400 steps
(steps 0..399). Errors double each step, so p-bit precision should stay accurate for
roughly p steps.

1. Check the environment: R version, Rmpfr (and its MPFR version), python3 with
   matplotlib and plotly. If something is missing, tell me instead of installing it,
   and skip only that part.
2. Reference: if reference.csv exists (columns step,x; 60-digit decimal strings), use it.
   Otherwise compute the 400 steps in R with Rmpfr at 2048 bits and save reference.csv
   with x as decimal strings with 60 significant digits.
3. Accuracy in R: run the 400 steps with
   - plain double (53 bits)
   - Rmpfr at precBits = 128
   - Rmpfr at precBits = 256
   IMPORTANT: create x(0) = 0.1 from the STRING "0.1" at the target precision
   (mpfr("0.1", precBits = ...)), never from a double. Use round-to-nearest.
   For each run report the first step where |x(n) - reference(n)| > 1e-6.
   Expected (from the C++ run): 36 for double, 115 for 128 bits, 242 for 256 bits.
   If C++ results exist in errors.csv: at 256 bits, compare R with C++ at step 200
   and report the largest difference (both use MPFR, so they should agree closely).
4. Speed in R: time the map for N steps at 53 (double), 128 and 256 bits.
   Choose N so each timed run takes 1 to 30 seconds (start with N = 1e4, then scale).
   Report nanoseconds per step.
5. Save results (append rows if the files exist, otherwise create with this header):
   - errors.csv:   language,bits,step,log10_abs_err   (all 400 steps, each run)
   - accuracy.csv: language,bits,first_bad_step
   - speed.csv:    language,bits,N,seconds,ns_per_step
6. Plots with Python, using ALL rows in the CSVs (every language present):
   - Interactive Plotly HTML precision.html (offline, include_plotlyjs=True):
     (a) log10 |error| vs step, one line per language and precision,
         hover shows language, bits, step, error;
     (b) bar chart of ns/step per language and precision (log scale).
   - A static matplotlib PNG of the same two plots (at most ~600 px wide);
     check it with view_image.
7. Look up anything you are unsure of with zim_query or R's built-in help
   (e.g. ?mpfr), and cite what you used.
8. List what you did not test. Stop after this and report.
```

### Python

```
Benchmark high-precision arithmetic in Python: accuracy and speed.
(This continues C++ and R benchmarks; use the file formats below exactly, and add rows
with language = "Python-gmpy2" / "Python-mpmath" to the CSV files if they exist,
otherwise create them.)

Task: the logistic map x(n+1) = 4 * x(n) * (1 - x(n)), x(0) = 0.1, steps 0..399.

1. Check the environment: Python version, gmpy2 (and its MPFR version), mpmath,
   matplotlib, plotly. If something is missing, tell me instead of installing it,
   and skip only that part.
2. Reference: if reference.csv exists (columns step,x), use it. Otherwise compute the
   400 steps with gmpy2 at 2048 bits and save reference.csv (60 significant digits).
3. Accuracy: run the 400 steps with
   - plain float (53 bits)
   - gmpy2 at precision 128 and 256 (round to nearest)
   - mpmath at prec = 128 and 256
   IMPORTANT: create x(0) = 0.1 from the STRING "0.1" at the target precision,
   never from a float.
   For each run report the first step where |x(n) - reference(n)| > 1e-6.
   Expected (from the C++ run): 36 for double, 115 for 128 bits, 242 for 256 bits.
   If other languages are in errors.csv: compare gmpy2 at 256 bits with them at
   step 200 and report the largest difference.
4. Speed: time the map for N steps at 53 (float), 128 and 256 bits, for gmpy2 and
   mpmath. Choose N so each timed run takes 1 to 30 seconds (start with N = 1e5,
   then scale). Report nanoseconds per step.
5. Save results (append rows if the files exist, otherwise create with this header):
   - errors.csv:   language,bits,step,log10_abs_err
   - accuracy.csv: language,bits,first_bad_step
   - speed.csv:    language,bits,N,seconds,ns_per_step
6. Plots using ALL rows in the CSVs (every language present):
   - Interactive Plotly HTML precision.html (offline, include_plotlyjs=True):
     (a) log10 |error| vs step, one line per language and precision,
         hover shows language, bits, step, error;
     (b) bar chart of ns/step per language and precision (log scale).
   - A static matplotlib PNG of the same two plots (at most ~600 px wide), with the
     legend outside the data area; check it with view_image.
7. Look up anything you are unsure of with zim_query or Python's built-in help
   (help(gmpy2.mpfr), help(mpmath.mpf)), and cite what you used.
8. List what you did not test. Stop after this and report.
```

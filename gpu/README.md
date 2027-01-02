# Deep zooms on a gaming card: exact pictures without fp64 hardware

Gaming cards are fast with single precision (fp32) and about 64 times weaker with double precision (fp64) on paper. Deep zooms into the Mandelbrot set need more precision than fp32. **Question: is a used Titan V, a card with strong fp64, worth 500 dollars for this, or can better maths do the same?**

**Answer for deep zooms: better maths is enough.** Two fp32 numbers used as one ("double floats"), and at great depth jumps over many steps at once, make the RTX 4070 Ti SUPER 2 to 9 times faster than the best exact way before, which was the processor with AVX-512.

| Width of the picture | Ryzen 9 9950X, fp64 | RTX 4070 Ti SUPER, fp64 | RTX 4070 Ti SUPER, double floats | Faster than the processor | Wrong points |
|---|---|---|---|---|---|
| 1e-5 | 0.64 s | 1.51 s | **0.29 s** | 2.2x | 0.2 % |
| 1e-11 | 0.20 s | 0.33 s | **0.058 s** | 3.4x | 0.2 % |
| 1e-16 | 0.74 s | 1.19 s | **0.19 s** | 4.0x | 0.2 % |
| 1e-22 | 0.91 s | 1.46 s | **0.14 s** (with jumps) | 6.7x | 0.6 % |
| 1e-28 | 2.09 s | 3.26 s | **0.23 s** (with jumps) | 9.2x | 0.4 % |

1920 x 1080 points, at most 50,000 steps, all with perturbation. Wrong points: the step at which a point escapes differs from a calculation with about 66 digits, for 1,000 random points. fp64 has 0 to 0.3 % there, plain fp32 7 to 22 %.

## What limits the cards

- **fp64: arithmetic**, 85 to 100 % of the time on the 4070 Ti SUPER. Not the amount of memory, a picture needs about 20 MB.
- **fp32: arithmetic (50 to 64 %) and reading the reference path and the rest (31 to 35 %).**
- With real fp64 the processor beats the card at every depth, 1.5 to 2.4 times.

## The same question for simulations: a million Lorenz runs

Each run has other settings (rho 0 to 250, sigma 1 to 50), 61,440 RK4 steps, and gives the largest Lyapunov exponent: chaotic or not?

| How | Seconds | Other verdict than fp64 on the card |
|---|---|---|
| RTX 4070 Ti SUPER, fp32 | 0.41 | 0.74 % |
| **RTX 4070 Ti SUPER, double floats** | **4.09** | 0.34 % |
| Ryzen 9 9950X, fp64, AVX-512 | 13.05 | 0.26 % |
| RTX 4070 Ti SUPER, fp64 | 20.66 | reference |
| Only luck: fp64 again, start changed by 1e-9 | | 0.40 % |

Chaotic runs never repeat exactly, so the last row is the measure: double floats and fp64 on the processor differ no more than luck does. The rule was fixed before the run: a Titan V pays off only if double floats are clearly worse than luck (over 0.5 points) **and** the Titan V, calculated from its fp64 speed (2.3 s), is at least 3 times faster than the best good way here. Neither is true (-0.06 points, 1.8 times).

## A whole field: turbulent waves, fp32 to fp256

The complex Ginzburg-Landau equation on a periodic grid, every point connected to its neighbours. Billion points per second, one point is a quarter of a time step:

| Field | Numbers | RTX 4070 Ti SUPER | Ryzen 9 9950X, AVX-512 | Titan V, calculated at its best |
|---|---|---|---|---|
| 512 x 512, fits into the cache | fp64 | 11.4 (double floats: **34.9**) | 20.2 | |
| 4096 x 4096 | fp64 | 12.6 (double floats: **14.0**) | 1.34 | 13.6 |
| 512 x 512 | "fp256" | 0.094 | **0.296** | 0.85 |

- **Big fields are limited by memory speed**, about 600 GB per second on the card and 64 on the processor. There real fp64 costs the gaming card almost nothing, and a Titan V brings no gain.
- **fp256 is pure fp64 arithmetic**, and the processor is 3.1 times faster than the card. Here a Titan V would be 2.9 times faster than the processor, just under the limit of 3 that was fixed before the run.
- "fp256" is four fp64 used as one number (212 bits, about 63 digits, checked with exact fractions). Card and processor give the same field at the end.
- Errors stay under 1 % until time 60 with fp32, 150 with double floats and 170 with fp64, compared with fp256.
- The processor numbers of the first run were wrong: one busy program in the background stopped all threads at every pass. The test now tries several thread counts and the fastest one counts.

## Limits of these numbers

- One run per machine, one place in the set. At another place they can differ.
- The processor code is vectorised but not tuned to the end, and it has no jumps with AVX-512.
- The reference path (about 0.1 s, once per place) and the table of jumps (about 0.03 s per picture) are made in slow Python and are not in the times.
- The laptop run of `skip.py` was several times slower in its first three pictures than the same work in the first test, so only its last two are useful for speed.
- A Titan V was not measured.

## Run it

Needs only Python and the NVIDIA driver: the programs of the card are already built (`kernels.fatbin`, source in `kernels.cu`) and are started through the driver. The processor part needs Linux and g++, and for `speed.py` AVX-512.

```bash
python3 speed.py      # fp32, fp64, card, processor, and where the time goes
python3 skip.py       # double floats and jumps
python3 cgle.py       # turbulent waves on a grid, fp32 to fp256
python3 lorenz.py     # a million Lorenz runs in fp64: does a Titan V pay off for simulations?
```

Results: [speed, PC](results/speed_rtx4070tisuper_9950x.md) · [speed, laptop](results/speed_rtx3070_laptop.md) · [jumps, PC](results/skip_rtx4070tisuper.md) · [jumps, laptop](results/skip_rtx3070_laptop.md) · [Lorenz, PC](results/lorenz_rtx4070tisuper_9950x.md) · [waves, PC](results/cgle_rtx4070tisuper_9950x.md)

**Who did what:** the questions, the runs on both machines and the decisions are mine, Claude wrote the code. Perturbation, rebasing and bilinear approximation are known methods of the deep zoom community, not new ones.

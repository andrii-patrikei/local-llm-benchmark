# Lorenz runs, amtii, 2027-01-01 17:14

Card: NVIDIA GeForce RTX 4070 Ti SUPER, 225 of 15994 MiB in use
1,048,576 runs, 61,440 steps each, rho 0 to 250, sigma 1 to 50

| How | Seconds | Speed | Typical error after 4 units of time | Other verdict (chaotic or not) | Exponent differs by |
|---|---|---|---|---|---|
| card, fp32 | 0.41 | 1006 % | 2e-05 | 0.74 % | 0.0750 |
| card, double floats | 4.09 | 100 % | 1e-12 | 0.34 % | 0.0723 |
| processor, real fp64 | 13.05 | 31 % | 9e-14 | 0.26 % | 0.0714 |
| card, real fp64 | 20.66 | 20 % | 3e-14 | 0.00 % | 0.0000 |
| (only luck: start 1e-9 off) | | | | 0.40 % | 0.0727 |

100 % is the fastest way without fp32. Chaotic means: exponent over 0.05. Here 66 % of the runs are chaotic.

Titan V, calculated and not measured: 2.30 s with real fp64, 1.8 times the fastest good way here

Against the processor: 5.7 times faster. A job of 10 hours on the processor would take 1.8 hours on a Titan V and 3.1 hours on this card with double floats

Rule 1, double floats not good enough: no (-0.06 points against luck)
Rule 2, at least 3 times faster: no (1.8)
**Verdict: not worth it for this kind of work**

Picture: lorenz_amtii.png
Ready. Send me lorenz_amtii.md and the picture

# Fractal speed test, andrii, 2027-01-01 16:38

Card 0: NVIDIA GeForce RTX 3070 Laptop GPU, 8191 MiB, 1073 MiB in use
Processor part: left out (it needs Linux, g++ and AVX-512)
Picture: 1920 x 1080, at most 50000 steps per point

Reference path: 50000 steps, 63 ms in slow Python, once per place

## Picture 3 wide, 14660 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0794 | 382.9 | 0.7 % |
| card 0 | direct fp64 | 2.1658 | 14.0 | 0.0 % |
| card 0 | perturb fp32 | 0.2324 | 130.8 | 0.3 % |
| card 0 | perturb fp64 | 5.5753 | 5.5 | 0.0 % |

## Picture 1e-05 wide, 6654 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0501 | 283.2 | 62.7 % |
| card 0 | direct fp64 | 1.2510 | 11.0 | 0.3 % |
| card 0 | perturb fp32 | 0.1320 | 104.6 | 7.0 % |
| card 0 | perturb fp64 | 3.5041 | 3.9 | 0.0 % |

## Picture 1e-11 wide, 2070 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0112 | 483.4 | 100.0 % |
| card 0 | direct fp64 | 0.3514 | 12.2 | 21.0 % |
| card 0 | perturb fp32 | 0.0415 | 103.5 | 9.7 % |
| card 0 | perturb fp64 | 0.9087 | 4.7 | 0.0 % |

Where the time goes, perturbation:

| Card 0, NVIDIA GeForce RTX 3070 Laptop GPU | fp32 | fp64 |
|---|---|---|
| Whole picture | 41.5 ms (100 %) | 908.7 ms (100 %) |
| pure arithmetic | 23.0 ms (56 %) | 676.3 ms (74 %) |
| waiting for the slowest neighbour | 4.5 ms (11 %) | 252.5 ms (28 %) |
| reading the reference path and the rest | 14.0 ms (34 %) | -20.0 ms (-2 %) |
| extra: copy to normal memory | 1.4 ms (3 %) | 1.5 ms (0 %) |

fp64 takes 21.9 times as long as fp32 on this card

Useful work in groups: 32 points of a card 91 %, 16 floats 93 %, 8 doubles of the processor 95 %

## Picture 1e-16 wide, 8290 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0095 | 570.9 | 100.0 % |
| card 0 | direct fp64 | 1.0400 | 16.7 | 100.0 % |
| card 0 | perturb fp32 | 0.1096 | 156.9 | 18.0 % |
| card 0 | perturb fp64 | 2.7328 | 6.3 | 0.0 % |

## Picture 1e-22 wide, 10391 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0113 | 481.8 | 100.0 % |
| card 0 | direct fp64 | 1.0403 | 16.9 | 100.0 % |
| card 0 | perturb fp32 | 0.1568 | 137.5 | 21.7 % |
| card 0 | perturb fp64 | 3.4274 | 6.3 | 0.3 % |

## Picture 1e-28 wide, 24243 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0165 | 328.8 | 100.0 % |
| card 0 | direct fp64 | 1.0816 | 16.2 | 100.0 % |
| card 0 | perturb fp32 | 0.3791 | 132.6 | 17.7 % |
| card 0 | perturb fp64 | 8.2896 | 6.1 | 0.3 % |

Where the time goes, perturbation:

| Card 0, NVIDIA GeForce RTX 3070 Laptop GPU | fp32 | fp64 |
|---|---|---|
| Whole picture | 379.1 ms (100 %) | 8289.6 ms (100 %) |
| pure arithmetic | 249.1 ms (66 %) | 7895.7 ms (95 %) |
| waiting for the slowest neighbour | -0.4 ms (-0 %) | 641.2 ms (8 %) |
| reading the reference path and the rest | 130.4 ms (34 %) | -247.4 ms (-3 %) |
| extra: copy to normal memory | 1.5 ms (0 %) | 1.4 ms (0 %) |

fp64 takes 21.9 times as long as fp32 on this card

Useful work in groups: 32 points of a card 99 %, 16 floats 99 %, 8 doubles of the processor 99 %


Ready. Send me result_andrii.md

# Fractal speed test, amtii, 2027-01-01 16:34

Card 0: NVIDIA GeForce RTX 4070 Ti SUPER, 15994 MiB, 225 MiB in use
Picture: 1920 x 1080, at most 50000 steps per point

Reference path: 50000 steps, 35 ms in slow Python, once per place

## Picture 3 wide, 14660 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0355 | 855.7 | 0.7 % |
| card 0 | direct fp64 | 1.2489 | 24.3 | 0.0 % |
| card 0 | perturb fp32 | 0.1145 | 265.5 | 0.3 % |
| card 0 | perturb fp64 | 3.0791 | 9.9 | 0.0 % |
| processor | direct fp32 | 0.2386 | 127.4 | 0.7 % |
| processor | direct fp64 | 0.4667 | 65.1 | 0.0 % |
| processor | perturb fp32 | 1.4849 | 20.5 | 0.3 % |
| processor | perturb fp64 | 2.0615 | 14.7 | 0.0 % |

## Picture 1e-05 wide, 6654 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0248 | 572.8 | 62.7 % |
| card 0 | direct fp64 | 0.6349 | 21.7 | 0.3 % |
| card 0 | perturb fp32 | 0.0683 | 202.0 | 7.0 % |
| card 0 | perturb fp64 | 1.5075 | 9.2 | 0.0 % |
| processor | direct fp32 | 0.1155 | 122.4 | 64.7 % |
| processor | direct fp64 | 0.2178 | 63.3 | 0.7 % |
| processor | perturb fp32 | 0.4994 | 27.6 | 7.0 % |
| processor | perturb fp64 | 0.6386 | 21.6 | 0.0 % |

## Picture 1e-11 wide, 2070 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0041 | 1330.1 | 100.0 % |
| card 0 | direct fp64 | 0.1342 | 32.0 | 21.0 % |
| card 0 | perturb fp32 | 0.0137 | 313.1 | 9.7 % |
| card 0 | perturb fp64 | 0.3276 | 13.1 | 0.0 % |
| processor | direct fp32 | 0.0206 | 98.1 | 100.0 % |
| processor | direct fp64 | 0.0693 | 61.9 | 22.0 % |
| processor | perturb fp32 | 0.1469 | 29.2 | 9.3 % |
| processor | perturb fp64 | 0.1963 | 21.9 | 0.0 % |

Where the time goes, perturbation:

| Card 0, NVIDIA GeForce RTX 4070 Ti SUPER | fp32 | fp64 |
|---|---|---|
| Whole picture | 13.7 ms (100 %) | 327.6 ms (100 %) |
| pure arithmetic | 6.9 ms (50 %) | 278.6 ms (85 %) |
| waiting for the slowest neighbour | 2.5 ms (18 %) | 57.2 ms (17 %) |
| reading the reference path and the rest | 4.3 ms (31 %) | -8.1 ms (-2 %) |
| extra: copy to normal memory | 0.5 ms (3 %) | 0.5 ms (0 %) |

fp64 takes 23.9 times as long as fp32 on this card

Useful work in groups: 32 points of a card 91 %, 16 floats 93 %, 8 doubles of the processor 95 %

## Picture 1e-16 wide, 8290 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0038 | 1415.7 | 100.0 % |
| card 0 | direct fp64 | 0.4379 | 39.7 | 100.0 % |
| card 0 | perturb fp32 | 0.0427 | 403.0 | 18.0 % |
| card 0 | perturb fp64 | 1.1931 | 14.4 | 0.0 % |
| processor | direct fp32 | 0.0205 | 98.6 | 100.0 % |
| processor | direct fp64 | 0.2581 | 64.6 | 99.7 % |
| processor | perturb fp32 | 0.5445 | 31.6 | 18.3 % |
| processor | perturb fp64 | 0.7435 | 23.1 | 0.0 % |

## Picture 1e-22 wide, 10391 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0040 | 1343.2 | 100.0 % |
| card 0 | direct fp64 | 0.4417 | 39.7 | 100.0 % |
| card 0 | perturb fp32 | 0.0549 | 392.3 | 21.7 % |
| card 0 | perturb fp64 | 1.4577 | 14.8 | 0.3 % |
| processor | direct fp32 | 0.0205 | 98.8 | 100.0 % |
| processor | direct fp64 | 0.2570 | 65.0 | 100.0 % |
| processor | perturb fp32 | 0.6695 | 32.2 | 20.7 % |
| processor | perturb fp64 | 0.9146 | 23.6 | 0.0 % |

## Picture 1e-28 wide, 24243 steps per point on average

| Who | How | Seconds | Billion steps per second | Wrong points |
|---|---|---|---|---|
| card 0 | direct fp32 | 0.0041 | 1329.3 | 100.0 % |
| card 0 | direct fp64 | 0.4420 | 39.7 | 100.0 % |
| card 0 | perturb fp32 | 0.1155 | 435.3 | 17.7 % |
| card 0 | perturb fp64 | 3.2550 | 15.4 | 0.3 % |
| processor | direct fp32 | 0.0165 | 122.9 | 100.0 % |
| processor | direct fp64 | 0.2593 | 64.5 | 100.0 % |
| processor | perturb fp32 | 1.5031 | 33.4 | 18.0 % |
| processor | perturb fp64 | 2.0869 | 24.1 | 0.3 % |

Where the time goes, perturbation:

| Card 0, NVIDIA GeForce RTX 4070 Ti SUPER | fp32 | fp64 |
|---|---|---|
| Whole picture | 115.5 ms (100 %) | 3255.0 ms (100 %) |
| pure arithmetic | 74.4 ms (64 %) | 3250.7 ms (100 %) |
| waiting for the slowest neighbour | 0.8 ms (1 %) | 86.1 ms (3 %) |
| reading the reference path and the rest | 40.3 ms (35 %) | -81.8 ms (-3 %) |
| extra: copy to normal memory | 0.5 ms (0 %) | 0.5 ms (0 %) |

fp64 takes 28.2 times as long as fp32 on this card

Useful work in groups: 32 points of a card 99 %, 16 floats 99 %, 8 doubles of the processor 99 %

| Processor, perturbation | 1 thread | 16 threads | 32 threads |
|---|---|---|---|
| fp32 | 1.503 s | 0.101 s (14.8x) | 0.102 s (14.7x) |
| fp64 | 2.402 s | 0.173 s (13.9x) | 0.138 s (17.4x) |

Ready. Send me result_amtii.md

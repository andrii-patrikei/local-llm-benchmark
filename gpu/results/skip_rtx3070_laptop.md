# Step skipping and double floats, andrii, 2027-01-01 16:54

Card 0: NVIDIA GeForce RTX 3070 Laptop GPU, 1073 of 8191 MiB in use
Processor part: left out
Picture: 1920 x 1080, at most 50000 steps per point, 1000 points checked exactly

Reference path: 67 ms in slow Python, once per place

## Picture 1e-05 wide, 6373 steps per point on average

| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |
|---|---|---|---|---|---|
| card 0 | fp64, as before | 10.6881 | 6654 | 0.0 % | 0 steps |
| card 0 | double floats | 1.8250 | 6654 | 0.2 % | 6 steps |
| card 0 | fp32 with jumps | 1.0150 | 6654 | 8.9 % | 8968 steps |
| card 0 | double floats with jumps | 2.1277 | 6654 | 0.2 % | 6 steps |
| card 0 | fp64 with jumps | 14.7378 | 6654 | 0.0 % | 0 steps |
| card 0 | fp64 with bold jumps | 14.7637 | 6654 | 0.0 % | 0 steps |
| card 0 | double floats with bold jumps | 2.1620 | 6654 | 0.2 % | 6 steps |

Table of jumps: 56 ms in slow Python, once per picture

## Picture 1e-11 wide, 2063 steps per point on average

| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |
|---|---|---|---|---|---|
| card 0 | fp64, as before | 2.9640 | 2070 | 0.1 % | 52 steps |
| card 0 | double floats | 0.4561 | 2070 | 0.2 % | 119 steps |
| card 0 | fp32 with jumps | 0.1811 | 1352 | 10.6 % | 636 steps |
| card 0 | double floats with jumps | 0.5183 | 2070 | 0.2 % | 119 steps |
| card 0 | fp64 with jumps | 4.0545 | 2070 | 0.1 % | 52 steps |
| card 0 | fp64 with bold jumps | 4.0787 | 2070 | 0.1 % | 52 steps |
| card 0 | double floats with bold jumps | 0.5637 | 2070 | 0.2 % | 119 steps |

Table of jumps: 62 ms in slow Python, once per picture

## Picture 1e-16 wide, 8266 steps per point on average

| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |
|---|---|---|---|---|---|
| card 0 | fp64, as before | 21.1686 | 8290 | 0.1 % | 1 steps |
| card 0 | double floats | 0.5022 | 8290 | 0.2 % | 322 steps |
| card 0 | fp32 with jumps | 0.0785 | 1546 | 16.7 % | 957 steps |
| card 0 | double floats with jumps | 0.5318 | 7077 | 0.6 % | 208 steps |
| card 0 | fp64 with jumps | 4.4416 | 8288 | 0.1 % | 1 steps |
| card 0 | fp64 with bold jumps | 2.7895 | 5111 | 1.1 % | 219 steps |
| card 0 | double floats with bold jumps | 0.4072 | 5111 | 1.1 % | 220 steps |

Table of jumps: 70 ms in slow Python, once per picture

## Picture 1e-22 wide, 10402 steps per point on average

| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |
|---|---|---|---|---|---|
| card 0 | fp64, as before | 3.8822 | 10391 | 0.3 % | 80 steps |
| card 0 | double floats | 0.6044 | 10391 | 0.6 % | 94 steps |
| card 0 | fp32 with jumps | 0.0661 | 1296 | 12.1 % | 518 steps |
| card 0 | double floats with jumps | 0.3280 | 4142 | 0.6 % | 92 steps |
| card 0 | fp64 with jumps | 3.0403 | 5541 | 0.1 % | 151 steps |
| card 0 | fp64 with bold jumps | 1.8806 | 3379 | 1.1 % | 413 steps |
| card 0 | double floats with bold jumps | 0.2762 | 3379 | 1.1 % | 413 steps |

Table of jumps: 70 ms in slow Python, once per picture

## Picture 1e-28 wide, 24265 steps per point on average

| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |
|---|---|---|---|---|---|
| card 0 | fp64, as before | 8.6198 | 24243 | 0.3 % | 34 steps |
| card 0 | double floats | 1.3386 | 24243 | 0.5 % | 85 steps |
| card 0 | fp32 with jumps | 0.0904 | 2538 | 9.6 % | 408 steps |
| card 0 | double floats with jumps | 0.5795 | 6479 | 0.4 % | 697 steps |
| card 0 | fp64 with jumps | 5.0769 | 9596 | 0.3 % | 34 steps |
| card 0 | fp64 with bold jumps | 2.3633 | 4343 | 1.3 % | 132 steps |
| card 0 | double floats with bold jumps | 0.4013 | 4344 | 1.3 % | 132 steps |

Table of jumps: 68 ms in slow Python, once per picture

Ready. Send me skip_andrii.md

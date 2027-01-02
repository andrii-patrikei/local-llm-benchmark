# Step skipping and double floats, amtii, 2027-01-01 16:53

Card 0: NVIDIA GeForce RTX 4070 Ti SUPER, 225 of 15994 MiB in use
Picture: 1920 x 1080, at most 50000 steps per point, 1000 points checked exactly

Reference path: 112 ms in slow Python, once per place

## Picture 1e-05 wide, 6373 steps per point on average

| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |
|---|---|---|---|---|---|
| card 0 | fp64, as before | 1.7393 | 6654 | 0.0 % | 0 steps |
| card 0 | double floats | 0.2895 | 6654 | 0.2 % | 6 steps |
| card 0 | fp32 with jumps | 0.1679 | 6654 | 8.9 % | 8968 steps |
| card 0 | double floats with jumps | 0.3428 | 6654 | 0.2 % | 6 steps |
| card 0 | fp64 with jumps | 2.3816 | 6654 | 0.0 % | 0 steps |
| card 0 | fp64 with bold jumps | 2.3833 | 6654 | 0.0 % | 0 steps |
| card 0 | double floats with bold jumps | 0.3445 | 6654 | 0.2 % | 6 steps |
| processor | fp64 with jumps | 3.7121 | same | 0.1 % | 1 steps |
| processor | fp64 with bold jumps | 3.5990 | same | 0.1 % | 1 steps |

Table of jumps: 37 ms in slow Python, once per picture

## Picture 1e-11 wide, 2063 steps per point on average

| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |
|---|---|---|---|---|---|
| card 0 | fp64, as before | 0.3724 | 2070 | 0.1 % | 52 steps |
| card 0 | double floats | 0.0578 | 2070 | 0.2 % | 119 steps |
| card 0 | fp32 with jumps | 0.0340 | 1352 | 10.6 % | 636 steps |
| card 0 | double floats with jumps | 0.0651 | 2070 | 0.2 % | 119 steps |
| card 0 | fp64 with jumps | 0.5090 | 2070 | 0.1 % | 52 steps |
| card 0 | fp64 with bold jumps | 0.5100 | 2070 | 0.1 % | 52 steps |
| card 0 | double floats with bold jumps | 0.0740 | 2070 | 0.2 % | 119 steps |
| processor | fp64 with jumps | 1.4863 | same | 0.1 % | 2 steps |
| processor | fp64 with bold jumps | 1.2136 | same | 0.1 % | 2 steps |

Table of jumps: 45 ms in slow Python, once per picture

## Picture 1e-16 wide, 8266 steps per point on average

| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |
|---|---|---|---|---|---|
| card 0 | fp64, as before | 1.3425 | 8290 | 0.1 % | 1 steps |
| card 0 | double floats | 0.1882 | 8290 | 0.2 % | 322 steps |
| card 0 | fp32 with jumps | 0.0510 | 1546 | 16.7 % | 957 steps |
| card 0 | double floats with jumps | 0.2064 | 7077 | 0.6 % | 208 steps |
| card 0 | fp64 with jumps | 1.8192 | 8288 | 0.1 % | 1 steps |
| card 0 | fp64 with bold jumps | 1.2264 | 5111 | 1.1 % | 219 steps |
| card 0 | double floats with bold jumps | 0.1639 | 5111 | 1.1 % | 220 steps |
| processor | fp64 with jumps | 4.8539 | same | 0.1 % | 1 steps |
| processor | fp64 with bold jumps | 3.3080 | same | 1.1 % | 192 steps |

Table of jumps: 46 ms in slow Python, once per picture

## Picture 1e-22 wide, 10402 steps per point on average

| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |
|---|---|---|---|---|---|
| card 0 | fp64, as before | 1.6295 | 10391 | 0.3 % | 80 steps |
| card 0 | double floats | 0.2279 | 10391 | 0.6 % | 94 steps |
| card 0 | fp32 with jumps | 0.0326 | 1296 | 12.1 % | 518 steps |
| card 0 | double floats with jumps | 0.1361 | 4142 | 0.6 % | 92 steps |
| card 0 | fp64 with jumps | 1.2941 | 5541 | 0.1 % | 151 steps |
| card 0 | fp64 with bold jumps | 0.8401 | 3379 | 1.1 % | 413 steps |
| card 0 | double floats with bold jumps | 0.1172 | 3379 | 1.1 % | 413 steps |
| processor | fp64 with jumps | 3.0031 | same | 0.4 % | 238 steps |
| processor | fp64 with bold jumps | 1.6720 | same | 1.1 % | 413 steps |

Table of jumps: 30 ms in slow Python, once per picture

## Picture 1e-28 wide, 24265 steps per point on average

| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |
|---|---|---|---|---|---|
| card 0 | fp64, as before | 3.6559 | 24243 | 0.3 % | 34 steps |
| card 0 | double floats | 0.5031 | 24243 | 0.5 % | 85 steps |
| card 0 | fp32 with jumps | 0.0411 | 2538 | 9.6 % | 408 steps |
| card 0 | double floats with jumps | 0.2259 | 6479 | 0.4 % | 697 steps |
| card 0 | fp64 with jumps | 2.1201 | 9596 | 0.3 % | 34 steps |
| card 0 | fp64 with bold jumps | 1.0279 | 4343 | 1.3 % | 132 steps |
| card 0 | double floats with bold jumps | 0.1583 | 4344 | 1.3 % | 132 steps |
| processor | fp64 with jumps | 4.4098 | same | 0.3 % | 411 steps |
| processor | fp64 with bold jumps | 2.2430 | same | 1.3 % | 132 steps |

Table of jumps: 30 ms in slow Python, once per picture

Ready. Send me skip_amtii.md

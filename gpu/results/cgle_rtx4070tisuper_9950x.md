# Turbulent waves (complex Ginzburg-Landau), amtii, 2027-01-01 17:37

Card: NVIDIA GeForce RTX 4070 Ti SUPER, 225 of 15994 MiB in use

## Speed, billion points per second (one point = a quarter of a time step)

| Field | Numbers | Card | Processor | Card against processor |
|---|---|---|---|---|
| 512 x 512 | fp32 | 66.8 |  |  |
| 512 x 512 | double floats | 34.9 |  |  |
| 512 x 512 | fp64 | 11.4 | 20.2 | 0.6x |
| 512 x 512 | fp256 (four fp64) | 0.0944 | 0.296 | 0.3x |
| 4096 x 4096 | fp32 | 28 |  |  |
| 4096 x 4096 | double floats | 14 |  |  |
| 4096 x 4096 | fp64 | 12.6 | 1.34 | 9.4x |

Processor with different numbers of threads, the fastest one counts: 512 fp64: 32 threads 9.4, 30 threads 8.86, 16 threads 20.2, 14 threads 14.7; 512 fp256 (four fp64): 32 threads 0.294, 30 threads 0.296, 16 threads 0.255, 14 threads 0.23; 4096 fp64: 32 threads 1.29, 30 threads 1.34, 16 threads 1.25, 14 threads 1.19

Big field with fp64: the card moves about 605 GB per second and does 391 billion sums per second, the processor 64 GB and 41 billion

## How long is each number type right? The same start, compared with fp256

| Numbers | Error after 5 units of time | Right (error under 1 %) until |
|---|---|---|
| fp32 | 1e-07 | 60 |
| fp64 | 2e-16 | 170 |
| double floats | 5e-15 | 150 |

Check: fp256 on the processor and on the card differ by 0e+00 at the end

## Titan V, calculated and not measured

| Job | Best here | Titan V at its best | Gain |
|---|---|---|---|
| Big field, fp64 quality | 14 | 13.6 | 1.0x |
| fp256 | 0.296 | 0.85 | 2.9x |

Rule a, big fields: **does not pay off**. Rule b, fp256: **does not pay off**

Picture: cgle_amtii.png
Ready. Send me cgle_amtii.md and the picture

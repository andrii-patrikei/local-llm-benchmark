# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| work_normal | 6144000 | 6144000 |
| work_growing | 2016000 | 2016000 |
| work_rival | 1996800 | 1996800 |
| error_normal | 13.473110217187903 | 13.473110217187905 |
| error_growing | 13.41714244108538 | 13.41714244108538 |
| error_rival | 14.484769736386285 | 14.484769736386278 |
| empty_normal | 52 | 52 |
| empty_growing | 51 | 51 |
| empty_rival | 57 | 57 |
| **Minutes of Muse** | 1.3 | 0.8 |
| **The program runs, seconds** | 1.42 | 0.64 |

- Example of Muse for work_normal, is it what you mean? 40 rounds x 600 pictures x 256 nodes = 6144000, not 40 or 256
- Example of Muse for work_growing, is it what you mean? 10x600x16 + 10x600x64 + 10x600x256 = 2016000, not the last stage alone
- Example of Muse for work_rival, is it what you mean? 13 rounds x 600 pictures x 256 nodes = 1996800, not 13 or 256
- Example of Muse for error_normal, is it what you mean? If three distances are 2, 3 and 4, the mean is 3, not the sum 9
- Example of Muse for error_growing, is it what you mean? If three distances are 2, 3 and 4, the mean is 3, not the sum 9
- Example of Muse for error_rival, is it what you mean? If three distances are 2, 3 and 4, the mean is 3, not the sum 9
- Example of Muse for empty_normal, is it what you mean? If only nodes 0, 1 and 2 win pictures among 5 nodes, the empty count is 2, not 3
- Example of Muse for empty_growing, is it what you mean? If only nodes 0, 1 and 2 win pictures among 5 nodes, the empty count is 2, not 3
- Example of Muse for empty_rival, is it what you mean? If only nodes 0, 1 and 2 win pictures among 5 nodes, the empty count is 2, not 3

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.

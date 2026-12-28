# Both agree

Both languages give the same numbers.

| Result | 1_cpp | 2_python |
|---|---|---|
| work_normal | 6144000 | 6144000 |
| work_growing | 2016000 | 2016000 |
| work_rival | 1996800 | 1996800 |
| error_normal | "13.47311021718789981" | 13.473110217187902 |
| error_growing | "13.41714244108537812" | 13.41714244108538 |
| error_rival | "14.48476973638628174" | 14.484769736386278 |
| empty_normal | 52 | 52 |
| empty_growing | 51 | 51 |
| empty_rival | 57 | 57 |
| **Minutes of Muse** | 0.6 | 0.7 |
| **The program runs, seconds** | 1.13 | 0.13 |

- Example of Muse for work_normal, is it what you mean? For 2 pictures, 3 nodes and 1 round, the work is 2 * 3 = 6, not 3
- Example of Muse for work_growing, is it what you mean? For 2 pictures, 3 nodes and 1 round, the work is 2 * 3 = 6, not 3
- Example of Muse for work_rival, is it what you mean? For 2 pictures, 3 nodes and 1 round, the work is 2 * 3 = 6, not 3
- Example of Muse for error_normal, is it what you mean? If two pictures have winner distances 2 and 4, the mean error is (2 + 4) / 2 = 3, not 6
- Example of Muse for error_growing, is it what you mean? If two pictures have winner distances 2 and 4, the mean error is (2 + 4) / 2 = 3, not 6
- Example of Muse for error_rival, is it what you mean? If two pictures have winner distances 2 and 4, the mean error is (2 + 4) / 2 = 3, not 6
- Example of Muse for empty_normal, is it what you mean? If there are 3 nodes and only nodes 0 and 1 win pictures, the empty count is 1
- Example of Muse for empty_growing, is it what you mean? If there are 3 nodes and only nodes 0 and 1 win pictures, the empty count is 1
- Example of Muse for empty_rival, is it what you mean? If there are 3 nodes and only nodes 0 and 1 win pictures, the empty count is 1

The program to use is in `1_cpp/test/`. Start it with `bash run.sh`.

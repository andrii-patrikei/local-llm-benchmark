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
| **Minutes of Muse** | 2.2 | 0.8 |
| **The program runs, seconds** | 1.34 | 0.61 |

- Example of Muse for work_normal, is it what you mean? One round with 600 pictures and 256 nodes counts 600 * 256 = 153600 distances, not 600 + 256.
- Example of Muse for error_normal, is it what you mean? If three pictures have winner distances 2, 5 and 5, the mean error is (2 + 5 + 5) / 3 = 4, not the sum 12 and not squared distances.
- Example of Muse for error_growing, is it what you mean? If three pictures have winner distances 2, 5 and 5, the mean error is (2 + 5 + 5) / 3 = 4, not the sum 12 and not squared distances.
- Example of Muse for error_rival, is it what you mean? If three pictures have winner distances 2, 5 and 5, the mean error is (2 + 5 + 5) / 3 = 4, not the sum 12 and not squared distances.
- Example of Muse for empty_normal, is it what you mean? Among 4 nodes, if only nodes 0 and 2 win pictures, the empty count is 2, not the number of winning nodes.
- Example of Muse for empty_growing, is it what you mean? Among 4 nodes, if only nodes 0 and 2 win pictures, the empty count is 2, not the number of winning nodes.
- Example of Muse for empty_rival, is it what you mean? Among 4 nodes, if only nodes 0 and 2 win pictures, the empty count is 2, not the number of winning nodes.

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.

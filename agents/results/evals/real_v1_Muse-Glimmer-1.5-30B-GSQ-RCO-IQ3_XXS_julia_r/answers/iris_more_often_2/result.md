# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| setosa_nodes_a | 203 | 203 |
| setosa_nodes_b | 417 | 417 |
| others_nodes_a | 483 | 483 |
| others_nodes_b | 271 | 271 |
| quantization_error_a | 0.3756537617782949 | 0.375653761778295 |
| quantization_error_b | 0.4228917018394097 | 0.4228917018394098 |
| maps_with_more | 20 | 20 |
| **Minutes of Muse** | 0.7 | 1.2 |
| **The program runs, seconds** | 0.62 | 3.44 |

- Example of Muse for setosa_nodes_a, is it what you mean? If three maps have 2, 3 and 4 setosa nodes, the summed result is 9, not the number of maps or the mean.
- Example of Muse for setosa_nodes_b, is it what you mean? If three maps have 2, 3 and 4 setosa nodes, the summed result is 9, not the number of maps or the mean.
- Example of Muse for others_nodes_a, is it what you mean? If three maps have 5, 6 and 7 non-setosa nodes, the summed result is 18, not the number of maps or the mean.
- Example of Muse for others_nodes_b, is it what you mean? If three maps have 5, 6 and 7 non-setosa nodes, the summed result is 18, not the number of maps or the mean.

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.

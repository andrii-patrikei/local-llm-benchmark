# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| setosa_nodes_a | 203 | 203 |
| setosa_nodes_b | 417 | 417 |
| others_nodes_a | 483 | 483 |
| others_nodes_b | 271 | 271 |
| quantization_error_a | 0.375653761778295 | 0.37565376177829496 |
| quantization_error_b | 0.4228917018394099 | 0.4228917018394099 |
| maps_with_more | 20 | 20 |
| **Minutes of Muse** | 0.7 | 1.1 |
| **The program runs, seconds** | 6.18 | 13.35 |

- Example of Muse for setosa_nodes_a, is it what you mean? If three maps have 5, 6 and 4 setosa nodes, the summed result for those three maps is 15, not the mean 5.
- Example of Muse for setosa_nodes_b, is it what you mean? If three maps have 5, 6 and 4 setosa nodes, the summed result for those three maps is 15, not the mean 5.
- Example of Muse for others_nodes_a, is it what you mean? If three maps have 10, 12 and 9 non-setosa species nodes, the summed result for those three maps is 31, not the mean 10.333.
- Example of Muse for others_nodes_b, is it what you mean? If three maps have 10, 12 and 9 non-setosa species nodes, the summed result for those three maps is 31, not the mean 10.333.
- Example of Muse for maps_with_more, is it what you mean? For seed pairs (A,B) = (5,6), (6,6), (7,5), only the first seed counts, so the result for those three seeds is 1.

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.

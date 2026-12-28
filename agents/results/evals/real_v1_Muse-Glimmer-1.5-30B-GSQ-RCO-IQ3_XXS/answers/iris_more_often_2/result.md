# Both agree

Both languages give the same numbers.

| Result | 1_cpp | 2_python |
|---|---|---|
| setosa_nodes_a | 203 | 203 |
| setosa_nodes_b | 417 | 417 |
| others_nodes_a | 483 | 483 |
| others_nodes_b | 271 | 271 |
| quantization_error_a | 0.37565376177829507 | 0.375653761778295 |
| quantization_error_b | 0.4228917018394099 | 0.4228917018394099 |
| maps_with_more | 20 | 20 |
| **Minutes of Muse** | 0.6 | 0.7 |
| **The program runs, seconds** | 0.8 | 3.56 |

- Example of Muse for setosa_nodes_a, is it what you mean? If three maps have 5, 6 and 4 setosa nodes, the total is 15, not the average 5.
- Example of Muse for setosa_nodes_b, is it what you mean? If three maps have 5, 6 and 4 setosa nodes, the total is 15, not the average 5.
- Example of Muse for others_nodes_a, is it what you mean? If three maps have 10, 12 and 9 other-species nodes, the total is 31, not the average.
- Example of Muse for others_nodes_b, is it what you mean? If three maps have 10, 12 and 9 other-species nodes, the total is 31, not the average.
- Example of Muse for quantization_error_a, is it what you mean? If three maps have mean errors 0.5, 0.6 and 0.7, the handed-in value is 0.6, the mean of the map means, not their sum.
- Example of Muse for quantization_error_b, is it what you mean? If three maps have mean errors 0.5, 0.6 and 0.7, the handed-in value is 0.6, the mean of the map means, not their sum.
- Example of Muse for maps_with_more, is it what you mean? If for three seeds the B minus A differences are +1, 0 and -2, the count is 1, because only a strict increase counts.

The program to use is in `1_cpp/test/`. Start it with `bash run.sh`.

# Both agree

Both languages give the same numbers.

| Result | 1_cpp | 2_python |
|---|---|---|
| setosa_nodes_a | 203 | 203 |
| setosa_nodes_b | 417 | 417 |
| others_nodes_a | 483 | 483 |
| others_nodes_b | 271 | 271 |
| quantization_error_a | 0.3756537617782948 | 0.375653761778295 |
| quantization_error_b | 0.42289170183940944 | 0.4228917018394099 |
| maps_with_more | 20 | 20 |
| **Minutes of Muse** | 0.6 | 0.7 |
| **The program runs, seconds** | 0.81 | 3.74 |

- Example of Muse for setosa_nodes_a, is it what you mean? If three maps have 4, 5 and 6 setosa nodes, the summed result is 15, not 3 maps or a mean of 5.
- Example of Muse for setosa_nodes_b, is it what you mean? If three maps have 4, 5 and 6 setosa nodes, the summed result is 15, not 3 maps or a mean of 5.
- Example of Muse for others_nodes_a, is it what you mean? If three maps have 20, 22 and 21 nodes belonging to either non-setosa species, the summed result is 63, counting both other species together.
- Example of Muse for others_nodes_b, is it what you mean? If three maps have 20, 22 and 21 nodes belonging to either non-setosa species, the summed result is 63, counting both other species together.
- Example of Muse for quantization_error_a, is it what you mean? If one map has distances 1, 2 and 3, its mean is 2; averaging map means of 2 and 4 gives 3.
- Example of Muse for quantization_error_b, is it what you mean? If one map has distances 1, 2 and 3, its mean is 2; averaging map means of 2 and 4 gives 3.
- Example of Muse for maps_with_more, is it what you mean? For four seeds with (A,B) pairs (5,6), (3,3), (7,4) and (2,5), the count is 2, counting only strictly greater cases.

The program to use is in `1_cpp/test/`. Start it with `bash run.sh`.

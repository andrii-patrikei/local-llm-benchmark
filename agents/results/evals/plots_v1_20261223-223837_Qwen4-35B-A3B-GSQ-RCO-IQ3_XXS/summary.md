# The eye test: who sees that something is wrong with a plot?

24 plots with one planted mistake and the same 24 without it. How it works: [plot_exam.py](../../../evals/plot_exam.py)

| Who looks | Mistakes found | ...and named the right kind | Found what the code misses | Good plots called wrong | Together with the code | Seconds per picture | Tokens |
|---|---|---|---|---|---|---|---|
| Code only (check_figure) | 7 of 24 | | | 0 of 24 | | 0 | 0 |
| Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | **22 of 24** | 21 | 16 of 17 | 1 of 24 | 23 of 24 | 13.2 | 614 |
| Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS | **18 of 24** | 18 | 13 of 17 | 1 of 24 | 20 of 24 | 18.6 | 2,481 |

Rule fixed before the first run: worth it with at least half of the mistakes that the code misses, and at most 2 good plots called wrong.

- **Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS: worth it.**
- **Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS: worth it.** 6 answers could not be read.

| Plot | Planted mistake | Code | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS |
|---|---|---|---|---|
| bars | wrong height | - | found | found |
| bars | bars not from zero | - | found | found |
| bars | long names | found | found | found |
| bars | title cut off | found | found | found |
| lines | names swapped | - | found | found |
| lines | one line hides another | found | found | no answer |
| lines | log scale that is none | - | found | found |
| lines | legend on the data | found | says it is fine | found |
| grid | one panel upside down | - | found | found |
| grid | no colour bar | - | found | found |
| grid | species missing in the legend | - | found | found |
| grid | empty panel | - | found | found |
| flowers | axis labels swapped | - | found | found |
| flowers | wrong unit | - | found | found |
| flowers | one species missing | - | found | found |
| flowers | points hide each other | found | found | says it is fine |
| matrix | rows and columns turned | - | found | found |
| matrix | row names reversed | - | found | no answer |
| matrix | dark numbers on dark cells | - | found | says it is fine |
| matrix | row names cut off | found | found | found |
| seeds | one covers the other | - | says it is fine | says it is fine |
| seeds | mean line in the wrong place | - | found | says it is fine |
| seeds | wrong number in the title | - | found | found |
| seeds | texts on each other | found | found | found |

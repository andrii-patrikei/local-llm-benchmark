# The eye test: who sees that something is wrong with a plot?

24 plots with one planted mistake and the same 24 without it. How it works: [plot_exam.py](../../../evals/plot_exam.py)

| Who looks | Mistakes found | ...and named the right kind | Found what the code misses | Good plots called wrong | Together with the code | Seconds per picture | Tokens |
|---|---|---|---|---|---|---|---|
| Code only (check_figure) | 7 of 24 | | | 0 of 24 | | 0 | 0 |
| Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS | **22 of 24** | 21 | 16 of 17 | 1 of 24 | 23 of 24 | 13.2 | 614 |

Rule fixed before the first run: worth it with at least half of the mistakes that the code misses, and at most 2 good plots called wrong.

- **Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS: worth it.**

| Plot | Planted mistake | Code | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS |
|---|---|---|---|
| bars | wrong height | - | found |
| bars | bars not from zero | - | found |
| bars | long names | found | found |
| bars | title cut off | found | found |
| lines | names swapped | - | found |
| lines | one line hides another | found | found |
| lines | log scale that is none | - | found |
| lines | legend on the data | found | says it is fine |
| grid | one panel upside down | - | found |
| grid | no colour bar | - | found |
| grid | species missing in the legend | - | found |
| grid | empty panel | - | found |
| flowers | axis labels swapped | - | found |
| flowers | wrong unit | - | found |
| flowers | one species missing | - | found |
| flowers | points hide each other | found | found |
| matrix | rows and columns turned | - | found |
| matrix | row names reversed | - | found |
| matrix | dark numbers on dark cells | - | found |
| matrix | row names cut off | found | found |
| seeds | one covers the other | - | says it is fine |
| seeds | mean line in the wrong place | - | found |
| seeds | wrong number in the title | - | found |
| seeds | texts on each other | found | found |

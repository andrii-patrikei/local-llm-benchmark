# The three lines: is Qwen worth a place behind Muse?

How it works: [line_exam.py](../../../evals/line_exam.py)

Line 1, one look of Muse: **14 of 15** wrong programs repaired, 1 are stuck.

| Stuck program | Muse | Qwen4 |
|---|---|---|
| short_library_centres_cpp_4 | 0 of 3 | 0 of 3 |
| **All tries** | **0 of 3** | **0 of 3** |
| Minutes for one try (middle of all) | 23.5 | 18.4 |

Rule fixed before the first run: Qwen gets the third line if it repairs at least 2 stuck programs in at least 2 of 3 tries that Muse repairs in none of its 3. Fewer than 4 stuck programs say nothing.

**Only 1 programs are stuck: too few to say anything.**

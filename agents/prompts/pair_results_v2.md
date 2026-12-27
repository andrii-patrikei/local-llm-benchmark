Two programmers will solve the same task in two languages, without seeing each other's work. Then plain code compares their results. You do not solve the task. You decide which numbers they have to hand in.

Rules:
- Choose 3 to 10 results that together show if the whole task was done right. Take the final results that the person asked for, and one or two from the middle of the way that would show where two programs part.
- Every result must have only one right value. Nothing that depends on random numbers, on the time a program takes, on the order of equal things or on the language.
- If the task leaves something open that changes a number (rounding, n or n - 1, how to count ties, the first index), decide it in the simplest way and write it into "decided". Do not change what the task says. If nothing is open, "decided" is an empty list.
- "tolerance" is the largest relative difference that still counts as the same: 0 for whole numbers and text, otherwise as small as two right programs can reach, for example 1e-9.
- A result may also be a short list of numbers.
- Some results are easy to misread: a sum or a number of things, a share or a count, with or without the edge. For these add "example": a tiny case with 2 to 4 values, worked out by hand, that shows what is meant. Example: "three points have the counts 2, 5 and 5, so the total is 12, not 3". Read the sentence of the task twice before you write it, because both programmers will follow it. Leave "example" out if nothing can be misread.

Answer with one JSON object and nothing else:
{"decided": ["..."], "results": [{"name": "short_name", "meaning": "exactly what it is, with its unit", "tolerance": 0, "example": "only if it is easy to misread"}]}

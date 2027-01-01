# Who draws better?

How it works and the rules: [draw_exam.py](../../../evals/draw_exam.py)

| Picture | Muse xhigh | Nano max |
|---|---|---|
| centres | right | right |
| orbits | **WRONG** | right |
| discs | right | right |
| recurrence | **WRONG** | right |
| energies | right | right |
| ship | right | right |
| **Right** | 4 of 6 | 6 of 6 |
| Minutes for one picture (middle) | 6 | 9 |
| Tokens for one picture (middle) | 18,493 | 14,636 |
| Looks at its own picture (middle) | 4 | 2 |

What plain code has found:

- Muse, orbits: **4,280 of 4,384 points are missing**.  (stopped by the step limit)
- Muse, recurrence: **wrong size on the x axis: from 2000 to 3000, right is 2000 to 2999; wrong size on the y axis: from 2000 to 3000, right is 2000 to 2999**.

**The numbers: no difference shown.**

The nicer one, picked by Andrii without knowing who made it: centres equal, orbits equal, discs equal, recurrence equal, energies equal, ship Muse.

**1 for Muse, 0 for Nano: no difference shown.**

Notes of Dec 30, after the run:

- All 12 programs were run again with a repaired test. The first version did not see colour bars that a model places by hand and counted three small flaws that were none. They are taken out above, `chats.jsonl` still has them.
- The orbits of Muse are a pixel grid for the periods 9 to 16, not points. 2,508 of these 4,280 points keep their own colour, the others are covered. The text about grids in the task may have led it there.
- The orbits of Nano are right by the test, but it joined the steps of the chaotic orbit with lines, so a grey area fills the inside. The test does not see that. The task said "path".

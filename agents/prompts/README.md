# Prompts

Instructions are files with a version in the name, so a change can be compared on the same evals
and old runs stay repeatable. `record.json` of every run notes the file and a hash of its text.

| Role | In use | Where |
|---|---|---|
| Coder | `coder_agent_v6.3.md` | step 5, evals |
| Reviewer | `reviewer_v3.md` | step 5, evals |
| Expert roles for ideas | `roles/*.md` | step 6 |
| Idea writer for a real method | `ideas_v1.md` | step 10 |
| Builder of one idea | `improver_v1.md` | step 10 |

## What changed in the coder prompt, and why

| Version | Change | Reason |
|---|---|---|
| v5.1 | Lessons of the benchmark, cut down to what applies here | First agent runs |
| v5.2, v5.3 | Words in their normal, strong meaning ("a corner region" is not "touches a corner") | One wrong verdict in the evals |
| v6.0 | Free of SOM words; the task's own rules come from `tasks/<name>/coder_notes.md` | Second task (fractals) |
| v6.1 | One library search before the main experiment; print the side effects of a change | A wider final sigma cut TE from 0.016 to 0.002 but raised QE from 0.37 to 0.48, and the verdict did not say so |
| v6.2 | Definitions of measures come from the lab's code, not from the library; never retype numbers into a script | Searches for "topographic error" returned the update rule; one run copied 20 values by hand |
| **v6.3** | If a claim compares two settings, the comparison on the same seeds decides | Two runs saw identical results and gave different verdicts |

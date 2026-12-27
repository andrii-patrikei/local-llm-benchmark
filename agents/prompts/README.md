# Prompts

Instructions are files with a version in the name, so a change can be compared on the same evals
and old runs stay repeatable. `record.json` of every run notes the file and a hash of its text.

| Role | In use | Where |
|---|---|---|
| Coder | `coder_agent_v6.3.md` | step 5, evals |
| Reviewer | `reviewer_v3.md` | step 5, evals |
| Expert roles for ideas | `roles/*.md` | step 6 |
| Idea writer for a real method | `ideas_v1.md`; with expert roles `ideas_v3.md` | step 10 |
| Expert roles for a real method | `experts/*.md` | step 10 `--roles`, step 11 |
| Builder of one idea | `improver_v1.md` | step 10 |
| Checks and repairs the program of another model | `code_reviewer_v1.md` | `evals/review_exam.py` |
| The same, and it knows that `check_figure` is allowed: 5 of the 6 right programs that Muse called wrong were only about that | `code_reviewer_v2.md` | `evals/hard_exam.py` |
| Builder of a whole program, in any language, that looks at its pictures | `builder_v1.md` | `evals/code_exam.py`, `evals/hard_exam.py`, next the new pipeline |
| Builder for any task from the phone. Lines with `[eyes]`, `[big]` or `[small]` are only for some jobs | `builder_free_v2.md` | [phone/](../phone/README.md) |
| Names the numbers that two programs have to hand in, and writes one of them | `pair_results_v2.md` (v1 without small examples), `pair_builder_v1.md` | `pair.py` |
| Is it an earlier idea in other words? | `twins_v1.md` | step 10, step 11 |
| What is an idea worth? (the sieve) | `rate_v1.md` | step 10, step 11 |
| Builder with the rules of the first tests, being compared with the short text | `builder_long_v1.md` | `evals/help_exam.py` |
| Added to a builder text if there is an offline library | `library_v2.md` | `evals/help_exam.py` |

## What changed in the coder prompt, and why

| Version | Change | Reason |
|---|---|---|
| v5.1 | Lessons of the benchmark, cut down to what applies here | First agent runs |
| v5.2, v5.3 | Words in their normal, strong meaning ("a corner region" is not "touches a corner") | One wrong verdict in the evals |
| v6.0 | Free of SOM words; the task's own rules come from `tasks/<name>/coder_notes.md` | Second task (fractals) |
| v6.1 | One library search before the main experiment; print the side effects of a change | A wider final sigma cut TE from 0.016 to 0.002 but raised QE from 0.37 to 0.48, and the verdict did not say so |
| v6.2 | Definitions of measures come from the lab's code, not from the library; never retype numbers into a script | Searches for "topographic error" returned the update rule; one run copied 20 values by hand |
| **v6.3** | If a claim compares two settings, the comparison on the same seeds decides | Two runs saw identical results and gave different verdicts |

**Builder texts.** `builder_long_v1.md` (1,030 words) is v5.2 of the [first instructions](../../docs/INSTRUCTIONS.md) for the tools
that the builder has today. Its rules come from the tests of December, mistakes of Qwen and habits of the better models. None was
written for the hard exam. What the sandbox does by itself is left out (no sudo, no installing). `builder_free_v2.md` for the phone has
three of these rules more than v1: a logarithmic colour scale for counts, more digits for deep zooms, and the order of a matrix in R and Julia.

`library_v1.md` only allowed the builder to search, and told it not to search for what it knows for certain. In the trial of Dec 24 Muse
wrote four programs and never searched. `library_v2.md` asks for two searches before the first file, and `write_file` waits for them.
The coder has had such a rule since v6.1.

**Idea writers.** `ideas_v2.md` was used until Dec 22. `ideas_v3.md` adds one condition: an idea must
be possible with what the method gets. In the role test 16 of 162 expert ideas needed the task or the
child of a recording, which the method never sees.

## The expert roles in `experts/`

21 experts from five fields, at least three per field, and `general`, the control without a field.
`python roles.py` lists them. What is different from the older `roles/` of step 6:

- **Principles, no questions.** The older files held questions about iris maps, and many ideas simply
  followed them. Now a role says in five or six points how its field sees the world. What that
  means for the method, the model has to find out.
- **The same length for everybody**, so that nobody wins by a longer text, and a variant with only the
  name of the role (`bio:name`) to see whether the text matters at all.
- **Always against the control.** Studies found that a role does not make a model know more. What it
  can do is make the ideas more different from each other.

Five of the seven biologists follow topics of Robert Sapolsky's course *Human Behavioral Biology*
(Stanford 2010, free on YouTube; lectures 10 to 12 were given by others). We used the topics, not
the text: the wording and the details are ours, from general textbook knowledge.

| Expert | Lectures | Used from them |
|---|---|---|
| Evolutionary biologist | 2, 3, 8 | selection, kinship, founders, slow and sudden change, how relatives are recognised |
| Ethologist | 1, 8, 9 | how categories deceive, fixed patterns, key signs, taking a sign away or exaggerating it |
| Neuroscientist | 10, 11, 13, 14 | connections that grow with use, inhibition, getting used to a signal, fast and slow memory |
| Endocrinologist | 12, 13 | feedback, set point, receivers that adapt, signals that work together |
| Biologist of complex systems | 21, 22 | local rules, swarms, variation that is not noise, small differences at the start |

Left out: genes and behaviour (4 to 7), because that field has changed a lot since 2010 (the best
known "depression genes" were [not confirmed](https://doi.org/10.1176/appi.ajp.2018.18070881) in
samples of up to 443,000 people); and sex, aggression, language, schizophrenia and individual
differences (15 to 20, 23 to 25), because they say nothing about how to sort recordings.

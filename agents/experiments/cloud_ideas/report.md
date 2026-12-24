# Haiku, Sonnet and Opus in the place of Qwen

Step 10 lets a local Qwen write ideas, build them and test them, while plain code judges. What happens when a cloud model takes its
place? Same start (right before the third block of Dec 22), same prompts, same order of the expert roles, same limits per idea, same
judge, same rule for keeping an idea. The [plan](plan.md) was written before the first idea.

![Best method so far against the number of ideas](progress.png)

## Result

| | Ideas | Better on the search seeds | Real gains* | Kept | Largest gain on fresh seeds |
|---|---|---|---|---|---|
| Haiku 5.5 | 20 | 4 | 0 | 0 | none |
| Sonnet 5.6 | 20 | 3 | 2 | 0 | +0.2 points |
| Opus 5.6 | 8 | 6 | **5** | **4** | +1.2 points |
| Qwen4-35B-A3B on the PC, first 20 ideas (same prompts) | 20 | 4 | 0 | 0 | none |
| Qwen4-35B-A3B on the PC, whole block | 90 | 13 | 2 | 2 | +1.5 points (whitening, idea 57) |

\* better on the search seeds, and again on fresh seeds and all five feature sets by more than two standard errors. "Kept" needs three.

After 8 ideas each: Opus 5 real gains, Sonnet 1, Haiku 0, Qwen 0. 5 of 8 against 2 of 90 is not luck (p = 0.000016, Fisher's exact test).
Haiku and Sonnet cannot be told apart from Qwen with 20 ideas each.

## The last method of each model, on seeds and children that nobody had used

| Recordings of unseen children in the right group | 54 children, ten new seeds | 27 locked children ([look 6](../../results/locked_log.md)) |
|---|---|---|
| Start, also Haiku and Sonnet | 95.1% | 95.0% |
| Qwen on the PC after 90 ideas | 96.9% (+1.8, +1.1 to +2.5) | 96.1% (+1.1, +0.3 to +1.9) |
| **Opus after 8 ideas** | 98.1% (+3.0, +2.5 to +3.5) | 97.5% (+2.5, +1.3 to +3.7) |
| A simple rule that sees the labels (LDA) | 97.8% | 97.4% |

In brackets: points against the start with the 95% interval over the children. Haiku and Sonnet kept nothing, so they end where they
started. Opus against Qwen: +1.1 points (+0.6 to +1.8) on the 54 children, +1.4 points (+0.3 to +2.4) on the 27. Without a label the last method of
Opus is as good as a simple rule that sees them all.

## Why were the ideas of Opus better?

**The measure, not the idea.** Crawling was recorded twice per child, and the maps cut it into two groups. The way out is to cut more
than seven groups and to join the closest ones. Three models had this idea. They differ in one word of it, "closest":

| Who | Closest means | Change on the search seeds |
|---|---|---|
| Qwen, idea 560 of the first night | shortest distance between the centres | -6.8 points |
| Qwen, idea 406 (third block) | distance within the groups against distance between them | dropped after its own tests, about -6 in `rqa` |
| Sonnet, its second idea | the maps put them together most often | -1.5 points |
| Opus, its first idea | shortest distance in units of the scatter inside the groups | **+4.1 points** |

Checked afterwards with the program of Opus, only this one line changed ([programs/checks](programs/checks)): +4.1 points in units of the
scatter, -3.4 with the same formula in plain units, -16.2 with the plain distance between the centres.

**The test of the reason.** Every builder has to say why its idea worked or not. Haiku and Sonnet wrote "guess" in 20 of 20 cases each.
Opus tested the reason in 7 of 8: about five scripts per idea instead of one, on seeds that the scorer does not use. These tests also
showed what was still wrong, and that became the next idea. All had the same limit of 14 tool calls and three looks.

**Details and order.** Sonnet's first idea was nearly the second one of Opus: a linear rule learns the groups and places the rows again.
All four combinations on the search seeds:

| | on the start | after the first idea of Opus |
|---|---|---|
| Sonnet's rule (ridge regression) | -0.1 | -0.8 |
| Opus' rule (linear discriminant) | +1.3 | **+2.4** |

## Is it the idea or the building?

Haiku, Sonnet and (on Dec 23, with `python experiments/given_ideas.py`) the local Qwen built the first four ideas of Opus from the text
alone, each on the method that Opus had at that moment. Gain on fresh seeds in points, standard error in brackets:

| Idea of Opus | built by Opus | built by Sonnet | built by Haiku | built by Qwen on the PC, three tries |
|---|---|---|---|---|
| Cut fourteen groups, then merge to seven | +1.19 (0.19), kept | +0.49 (0.16), kept | +0.49 (0.16), kept | +0.49 (0.16), kept. One hidden bug, one never ran |
| Replay the groups into a linear discriminant | +0.88 (0.33) | +0.90 (0.28), kept | +0.90 (0.28), kept | +0.90 (0.28), kept, three times |
| Second round of maps in fluctuation units | +0.76 (0.22), kept | +0.64 (0.24) | +0.62 (0.24) | +0.03 (0.24)*, +0.53 (0.25), +0.53 (0.24) |
| Many cuts at several scales vote | +0.25 (0.06), kept | +0.19 (0.05), kept | +0.18 (0.06), kept | +0.23 (0.06), +0.17 (0.05), +0.32 (0.07), all kept |
| Together | +3.1 | +2.2 | +2.2 | **+1.7** with one try, **+2.2** with the best of three |

\* The test stopped this one after five seeds. With all twenty it has +0.31 (0.23), so it is not a bad build.

"One try" is the mean of the three, a failed one counts as 0. "The best of three" takes the try with the best score on the search seeds, so
the choice does not see the fresh seeds. Before the run the rule was: with +1.1 or more the building can stay at home.

So the idea is the bottleneck. Small models, the local Qwen included, get about 70% of the gain with it. The rest is what Opus changed while
testing, mostly in the first idea (28 small groups instead of 14). Haiku and Sonnet never saw each other's programs and still wrote
practically the same method for the first three ideas (the same groups in 10 of 10 splits), and the good builds of Qwen have about the same gains.

**A good idea can die of a bad build.** In one of the twelve tries Qwen forgot that a merged group has the rows of both parts. Nothing crashed,
the score was 2.3 points worse than before, and Qwen wrote "the idea loses" and gave a reason for it. With one word corrected
(`_stats(Ztr, mapping[lab], current)` instead of `lab`) the same program gets the same +1.24 on the search seeds and +0.49 on fresh ones as the
good build. Another try got no score at all: Qwen found two bugs in its own loop and stopped at the third. So one build per idea is not
enough. Three are cheap: the twelve tries took 26 minutes, with three agents side by side.

Did Qwen look at the programs of Opus? It could have, the sandbox showed it the folder of the agents. Its programs are not more like those of
Opus than like those of Haiku and Sonnet, and its gains are those of Haiku and Sonnet, not those of Opus. Since Dec 23 the folder is hidden.

## Two more local runs (Dec 23): may the writer think first, and does another model do better?

In step 10 Qwen writes its ideas without thinking first, because that saves time. The cloud models could think, so the comparison was not
fair. [idea_race.py](../idea_race.py) repeats the 20 ideas on the PC with one model that thinks, writes and builds, like the cloud models did.

| | Ideas | Real gains | Kept | Largest gain | Time for everything |
|---|---|---|---|---|---|
| Qwen4-35B-A3B, thinks first | 20 | 1 | 1 | +0.8 points | 34 minutes |
| Muse Glimmer 1.5 30B, thinks first (medium) | 20 | 0 | 0 | none | 16 minutes |
| Qwen4-35B-A3B, block 3, no thinking | 90 | 2 | 2 | +1.5 points | 2 hours, three agents |

The rule, fixed before: 3 or more real gains in 20 ideas are clearly better than 2 in 90. Neither got there. So thinking first does not explain
the distance to Opus (5 of 8 against 1 of 20: p = 0.003), and neither does the choice of the local model: 3 real gains in 130 ideas together.
Both runs used a newer engine (llama.cpp build 13656) than block 3.

The one gain of Qwen takes half of the strongest common direction out of the 27 features: +0.81 (0.21) on fresh seeds, and on ten new seeds 96.0%
instead of 95.1% (+0.9, +0.5 to +1.3, 54 children). Again a better measure, as with whitening.

**The same idea six more times.** "Cut more groups, then join the closest" came up in both runs, with other meanings of "closest":

| Who | Closest means | Change on the search seeds |
|---|---|---|
| Qwen, idea 105 | shortest distance between the group means, eight groups | -5.2 points |
| Qwen, idea 109 | the maps put them together most often, after a cut through the loosest group | -5.1 points |
| Qwen, idea 112 | the maps put them together most often, ten groups | -0.5 points |
| Muse, idea 106 | the maps put them together most often, eight groups | -0.5 points |
| Muse, idea 113 | links between two groups against all links of the smaller one, nine groups | dropped after its own test |
| Muse, idea 119 | the weaker votes between two groups, twelve groups | dropped after its own test |
| Opus, for comparison | shortest distance in units of the scatter inside the groups | **+4.1 points** |

**What the local writers lack is a look at the data.** They propose from a summary of earlier results. Qwen writes in its notes "We cannot test, but
propose". Opus tested while it was building, and took its next idea from what was still wrong. The next test: the writer may run scripts first.

## Strong and weak points

| Model | Building | Real gains from its own ideas | Weak point |
|---|---|---|---|
| Qwen4-35B-A3B, PC | 3 of 4 ideas of Opus kept, but not in every try. Of its own ideas 70 of 90 got a score | 2 of 90 | Repeats itself: 31 of 124 ideas were earlier ones in other words. Guesses the reason in 77 of 90 |
| Muse Glimmer 1.5 30B, PC | 47 of 49 claims, Qwen 46, with a third of the tokens. 18 of its 20 ideas got a score | 0 of 20 | Sees what is wrong and picks the wrong measure. Guesses the reason in 20 of 20 |
| NemoChonk 95B, laptop | wrote ideas only | 0 of 60 (first night, other start) | Almost three times bigger than Qwen, but no better ideas |
| Haiku 5.5 | 3 of 4 ideas of Opus kept | 0 of 20 | Small, careful changes: 9 of 20 moved the result by 0.1 points or less |
| Sonnet 5.6 | 3 of 4 ideas of Opus kept | 2 small ones of 20 | Right direction, wrong detail: two of its ideas were nearly those of Opus |
| Opus 5.6 | yes | 5 of 8 | Slow. It compares many versions on the same 54 children, which can fool it: +3.0 points there, +2.5 on the 27 set aside |

So Haiku and Sonnet have the same weak point as the local models: they can write the code, but their ideas rarely work. Size alone does not
change that. The one large gain of Qwen, whitening, is a better measure too: distances in units of the scatter of all recordings, where Opus
takes the scatter inside the groups. All ideas side by side: [comparison.md](comparison.md).

## What this means for the local system

- **Buy the ideas, keep the work at home.** A few pages of ideas from a large model, building and testing on the PC.
- **Build every idea three times** and keep the best on the search seeds. If two builds of the same idea differ a lot, one of them has a bug.
- **Fewer ideas, more tests of the reason.** A builder that ends with "guess" gives the next writer little to work with. In the next
  problem the loop should ask for a script that shows what is still wrong, and pass its output on.
- **Little is left here.** With these features a simple rule that sees the labels gets 97 to 98%, and the last three ideas of Opus brought
  nothing more.

## What it does not show

- One agent wrote the ideas and built them, and it remembered its last four ideas. In the local loop the writer and the three builders
  only share a short summary. Haiku and Sonnet had the same advantage, though.
- Opus wrote 8 ideas, not 20. It needs much longer per idea, and all shared two processor cores.
- The builders may use the labels of the 54 children in their own tests (Qwen's too). Opus did it most, for its last idea it compared
  about 60 versions. So the numbers on the 54 children are optimistic. The 27 locked ones are free of that.
- One run per model, one problem. The ideas of Opus build on each other, so they are not independent tries.

## How it was run

Each model worked as an agent with a shell in its own folder and one command, `loop`, that prints the next instruction and does the scoring
([engine/race.py](engine/race.py), it calls the functions of step 10). A log of all opened files shows that none of them looked at
earlier results. The scripts in `engine/` have the paths of the machine they ran on.

| File | What |
|---|---|
| [comparison.md](comparison.md) | All models side by side, local and cloud, written by [compare.py](compare.py) |
| [models/](models) | The complete runs in the same form as the local ones: every idea, script, output and scored version. Local models that repeat the race ([idea_race.py](../idea_race.py)) get their folder here, too |
| [builders/](builders) | The four ideas of Opus as Sonnet and Haiku built them |
| [ideas.jsonl](ideas.jsonl), [builds.jsonl](builds.jsonl) | The same in short |
| [programs/](programs) | The start, every program that Opus kept, the checks with other measures |
| [final_dev.json](final_dev.json), [final_locked.json](final_locked.json) | The final check |
| [sessions.jsonl](sessions.jsonl) | Tokens per session |

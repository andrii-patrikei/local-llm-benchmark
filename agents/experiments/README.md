# Experiments

Controlled experiments that answer one question each. Each has a script, a folder with its data and
a report. No language model is needed to repeat them, except for the last three.

| Script | Question | Answer |
|---|---|---|
| `child_zscore.py` | What if every child is compared with itself instead of with all children? | The published map rises from 73% to 92%, all methods that see no labels gain 7 to 19 points, also on 27 children set aside. [Report](child_zscore/report.md) |
| `whitening.py` | Does the best idea of the local models hold up: features that do not repeat each other? | Partly. With small maps that vote: +1.6 points on 54 children, +0.8 on the 27 set aside. The published map gets worse. [Report](whitening/report.md) |
| `movement_reading.py` | Can the groups in a map of children's movements be read better? | Yes: +4 to +5 points with the same map, also on 27 children set aside. [Report](movement_reading/report.md) |
| `meanfield.py` | Can forgetting be forecast without fitting anything? | Yes, up to a learning rate of 0.05: R² 0.993 over 359 settings. [Report](meanfield/report.md) |
| `findings_recheck.py` | Do the team's findings hold with 1,000 random seeds? | The effects do. All three "no difference" findings were wrong. [Report](findings_recheck/report.md) |
| `critical_period.py` | When does a map stop changing? (iris, wine, breast cancer, digits) | When the neighbourhood gets narrow. [Data](critical_period/results.csv), chart on the results page |
| `pull_rule.py` | Does one number decide when it locks? | The first formula: no. Learning rate times sigma cubed: only for one grid size and duration. [Report](pull_rule/report.md) |
| `pull_rule_qwen/` | The same claims, tested blind by Qwen | Same answers on all four claims |
| `cloud_ideas/` | What if Haiku, Sonnet or Opus has the ideas in step 10 instead of Qwen? | Opus: 5 real gains in 8 ideas. Haiku and Sonnet: 2 small ones in 40. Qwen: 2 in 90. Small models, the local Qwen included, can build the ideas of Opus from the text alone. [Report](cloud_ideas/report.md), [side by side](cloud_ideas/comparison.md) |
| `given_ideas.py` | Can the local Qwen build the ideas of Opus? | Yes: +1.7 points with one try, +2.2 with the best of three, as much as Haiku and Sonnet. Opus itself: +3.1. [Report](cloud_ideas/report.md#is-it-the-idea-or-the-building) |
| `idea_race.py` | Do local models have better ideas when they may think first? | No: Qwen 1 real gain in 20 ideas, Muse Glimmer 1.5 30B 0 in 20. Opus had 5 in 8. [Report](cloud_ideas/report.md#two-more-local-runs-dec-23-may-the-writer-think-first-and-does-another-model-do-better) |

```bash
python experiments/movement_reading.py --help
```

Run by Claude, except `pull_rule_qwen/`, `given_ideas.py` and `idea_race.py`. All but `cloud_ideas/` can be repeated on the PC.

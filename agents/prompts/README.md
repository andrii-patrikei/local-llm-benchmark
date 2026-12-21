# Prompts

Versioned instructions for each agent role (researcher_v1.md, coder_v1.md, coder_v5.1-agent.md).
Coming with run.py; for now the prompts are inside step2_one_hypothesis.py.

coder_agent_v6.1.md (default for step5_agent.py): v6.0 plus two rules, after the
2026-12-20 runs. 1) With search_library, make one search before the main experiment
(the agent never searched with v6.0). 2) When a change improves the claimed metric,
print the other metrics on the same runs (a wider final sigma cut TE 0.016 -> 0.002
but raised QE 0.37 -> 0.48, and the verdict did not say so).

coder_agent_v6.2.md (default): v6.1 plus: metric definitions come from the lab
module's code, not the library (Wikipedia's SOM article has no TE definition, so
searches for it returned the update rule); the search is about known effects and
trade-offs instead; and never retype earlier numbers into a script (a run copied
20 TE values by hand and once imported a made-up "scipy_stub").

coder_agent_v6.3.md (default): v6.2 plus one verdict rule. In the 2026-12-20 batch
both runs of "init=normal gives lower, more stable TE than data" found the two
inits identical per seed, but one said PARTLY_SUPPORTED because the prediction
(mean TE < 0.0267, seed 42's value) held, the other REJECTED. The hypothesis
compares two settings, so the comparison on the same seeds decides.

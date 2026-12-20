# Prompts

Versioned instructions for each agent role (researcher_v1.md, coder_v1.md, coder_v5.1-agent.md).
Coming with run.py; for now the prompts are inside step2_one_hypothesis.py.

coder_agent_v6.1.md (default for step5_agent.py): v6.0 plus two rules, after the
2026-12-20 runs. 1) With search_library, make one search before the main experiment
(the agent never searched with v6.0). 2) When a change improves the claimed metric,
print the other metrics on the same runs (a wider final sigma cut TE 0.016 -> 0.002
but raised QE 0.37 -> 0.48, and the verdict did not say so).

## Review (838 tokens, 5.5 s)

**Status:** CORRECTIONS

- [major] **This is because the unused nodes keep their starting values, so the start cannot affect QE.**: This causal/mechanistic explanation is not tested by any script. step01.py only compares QE values; it never records which nodes win samples, how many nodes are unused, or whether the init argument is actually used by som_lab.train_som. The exact identity (max |difference| = 0.0 across all 10 seeds) is at least as consistent with train_som ignoring the init='uniform' argument (a possible bug), which no output distinguishes. This should be reported as an untested explanation or removed. _(evidence: stdout: "mean QE data: 0.3711  uniform: 0.3711" and "max |difference|: 0.0" — no script output reports unused nodes or how train_som handles init)_


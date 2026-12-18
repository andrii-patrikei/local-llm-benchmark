## Review (1217 tokens, 7.41 s)

**Status:** CORRECTIONS

- [major] **This is because the unused nodes keep their starting values, so the start cannot affect QE.**: This causal/mechanistic explanation is not tested by any script. No output inspects the trained grid, counts which nodes are winners ('unused nodes'), or shows whether the init parameter is actually used by train_som. With 8x5 = 40 nodes and 150 samples, it is not established that any nodes go unused, and the exact identity of results (max difference 0.0) is equally consistent with the init argument being ignored by the training routine. The claim should either be marked untested or supported by a script that inspects the winner counts / the initialization path. _(evidence: step01.py output contains only: 'mean QE data: 0.3711  uniform: 0.3711', 'seeds where uniform is lower: 0 of 10', 'max |difference|: 0.0' — nothing about unused nodes or how init is handled.)_


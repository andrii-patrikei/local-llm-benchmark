# Literature scout

**Finding:** Critical period: if one species is no longer shown, the others take over its nodes as long as sigma is large, but not late in training. Share of its nodes a species keeps after 2,000 steps without it (20 seeds; setosa / virginica): lesion at step 6,000: 0.33 / 0.61; 8,000: 0.84 / 0.79; 9,000: 0.99 / 0.94. The window closes around sigma 0.6 to 0.7. Mostly sigma, not alpha: a finished map with alpha 0.01 and sigma raised to 1.0 reorganises again (setosa keeps 0.50), with alpha 0.05 and sigma 0.5 it does not (0.98).

**In our library:** partly_known (but no supporting passage passed the check: do not rely on this)

None of the passages directly test reorganization after removing a data cluster mid-training, which is the core of the finding. P1 and P6 provide relevant context: the neighborhood radius (sigma) controls how widely updates propagate, which is the parameter the finding identifies as gating the critical period. The specific claim that sigma, not alpha, determines whether a finished map reorganises after a species is removed is not covered anywhere in these passages.

**Not covered by any passage:** The demonstration that sigma alone (with low alpha) can reactivate reorganization in a fully converged map, and the quantitative species-specific recovery curves as a function of lesion timing and sigma, are not addressed by any passage.

**Suggested test:** Run the lesion experiment from the finding on a standard Kohonen map (same neighborhood function form) with sigma swept from 0.3 to 1.5 and alpha fixed at 0.01, measuring recovery curves for each held-out class, and compare against a Gaussian neighborhood kernel width interpretation as in P6's kernel-smoothing framework.

## Supports

- none

## Contradicts

- none

## Related

- **Performance evaluation of the self‐organizing map for feature extraction (2006, 417 citations)** `W2121719215` (som): Reports how map quality varies with neighborhood radius and neighborhood function across training iterations, touching the same parameters but not testing recovery after losing a data category. Proof: "for different neighborhood functions and radii"
- **Self-Organization as an Iterative Kernel Smoothing Process (1995, 153 citations)** `W2015494643` (som): Interprets the batch SOM as kernel smoothing where the neighborhood width acts as kernel span, conceptually relevant to how neighborhood width (sigma) governs how widely weight updates spread across the map. Proof: "neighborhood width is decreased"
- **Optimal division of data for neural network models in water resources applications (2002, 359 citations)** `W1912463333` (som): Describes the standard Kohonen SOM including neighborhood sets for lateral interaction, providing background on the mechanism but not testing post-lesion recovery. Proof: "lateral interaction with neighboring PEs is enforced"

## How it was checked

- 10 passages from 9 works; 3 labels kept, 1 dropped by code
  - dropped P2: the quoted words are not in the passage (related dropped)
- Code checks that the quoted words are in the passage, not that the label is right: read the passages before citing.
- Not found means not found in this library, not that nobody has done it.

| Query | Hits | Ranking |
|---|---|---|
| self-organizing map neighborhood size reorganization | 2 | rerank |
| Kohonen map topology preservation neighborhood function | 2 | rerank |
| cortical map plasticity deafferentation critical period | 2 | rerank |
| somatosensory barrel cortex lesion map reorganization | 0 | rerank |
| self-organizing map stability forgetting catastrophic interference | 2 | rerank |
| Kohonen algorithm convergence frozen training neighborhood | 2 | rerank |

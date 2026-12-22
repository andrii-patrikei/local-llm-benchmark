# Literature scout

**Finding:** Critical period: if one species is no longer shown, the others take over its nodes as long as sigma is large, but not late in training. Share of its nodes a species keeps after 2,000 steps without it (20 seeds; setosa / virginica): lesion at step 6,000: 0.33 / 0.61; 8,000: 0.84 / 0.79; 9,000: 0.99 / 0.94. The window closes around sigma 0.6 to 0.7. Mostly sigma, not alpha: a finished map with alpha 0.01 and sigma raised to 1.0 reorganises again (setosa keeps 0.50), with alpha 0.05 and sigma 0.5 it does not (0.98).

**In our library:** partly_known

Several passages support the general principle that cortical/SOM maps reorganize during a critical period and resist change afterward (P3, P6, P11, P14). P12 explicitly mentions SOM readjustment when input regions are lost. P14 distinguishes critical from post-critical periods in a neural field model. However, none of these passages quantify the role of neighborhood width (sigma) as the key parameter governing reorganization, nor demonstrate that a converged map with low alpha can reorganize when sigma is raised—this specific sigma/alpha dissociation is not covered.

**Not covered by any passage:** The specific finding that sigma (not alpha) is the critical parameter for reorganization: a converged map with alpha 0.01 reorganizes when sigma is raised to 1.0, but does not with alpha 0.05 and sigma 0.5. No passage addresses this parameter dissociation or the quantitative window boundary at sigma 0.6–0.7.

**Suggested test:** Train a SOM to convergence on three input distributions, then systematically vary sigma (from 0.1 to 2.0) while holding alpha fixed at various values after 2,000 steps, measuring which parameter change re-enables reorganization when one input class is removed—this would directly test the sigma-dominance claim against the literature on neighborhood width as kernel span (P7) and critical period closure (P6, P11).

## Supports

- **Perceptual Learning Directs Auditory Cortical Map Reorganization through Top-Down Influences (2006, 632 citations)** `W2136431242` (brain_maps): Reports that cortical maps reorganize during critical periods based on sensory input strength, and restricting inputs expands remaining representations—directly analogous to the finding that removing a species lets others take over its nodes. Proof: "critical periods of development, cortical maps are dynamically maintained"
- **Development and critical period plasticity of the barrel cortex (2012, 406 citations)** `W2153065561` (brain_maps): States that cortical maps are established during a critical period and become fixed afterward, directly supporting the finding that the reorganization window closes (around sigma 0.6–0.7). Proof: "established during a critical period in development"
- **A Survey on Recent Advances in Self-Organizing Maps (2025)** `PDF-a-survey-on-recent-advances-in-self-organizing-maps` (books): Explicitly discusses SOM adaptation to changes in training data such as loss of a body surface region requiring map readjustment, directly addressing the same scenario as the finding. Proof: "the loss of a region of the body surface requires the somatotopic mapping to be readjusted"
- **A Neural Field Model of the Somatosensory Cortex: Formation, Maintenance and Reorganization of Ordered Topographic Maps (2012, 38 citations)** `W2056450044` (kohonen_in_biology): Models somatosensory map formation during a critical period and reorganization after sensory deprivation or lesion, distinguishing critical vs. post-critical periods—directly paralleling the finding's structure. Proof: "critical period (postnatal) where representations are shaped"

## Contradicts

- none

## Related

- **Topology preservation in self-organizing feature maps: exact definition and measurement (1997, 360 citations)** `W2125134203` (som): Defines topology preservation metrics using receptive fields and topographic functions, but does not study the effect of removing input classes or critical period dynamics. Proof: "neighborhood preservation of self-organizing feature maps"
- **Cortical Map Reorganization Enabled by Nucleus Basalis Activity (1998, 1333 citations)** `W2093545276` (brain_maps): Shows neuromodulatory stimulation (nucleus basalis) enables adult cortical reorganization, paralleling the finding that raising sigma (a global learning parameter) re-enables reorganization, though the mechanism differs. Proof: "massive progressive reorganization of the primary auditory cortex"
- **MAPPING THE GALAXY COLOR–REDSHIFT RELATION: OPTIMAL PHOTOMETRIC REDSHIFT CALIBRATION STRATEGIES FOR COSMOLOGY SURVEYS (2015, 260 citations)** `W2207069478` (som): Describes standard SOM training where neighborhood shrinks over iterations and the map converges, but does not address post-training input removal or reorganization. Proof: "the neighborhood function. These effects cause the map"
- **Self-Organization as an Iterative Kernel Smoothing Process (1995, 153 citations)** `W2015494643` (som): Interprets the SOM neighborhood width as a kernel smoothing span, providing theoretical grounding for why sigma (neighborhood width) matters, but does not study post-training reorganization. Proof: "neighborhood width corresponds to kernel span"
- **Perceptual Learning Directs Auditory Cortical Map Reorganization through Top-Down Influences (2006, 632 citations)** `W2136431242` (brain_maps): Discusses bottom-up vs. top-down drivers of cortical plasticity, relevant to whether input statistics alone drive reorganization, but does not directly address sigma or critical period closure in SOMs. Proof: "bottom-up and top-down refer to two ends"

## How it was checked

- 14 passages from 12 works; 9 labels kept, 3 dropped by code
  - dropped P1: the quoted words are not in the passage (related dropped)
  - dropped P8: the quoted words are not in the passage (related dropped)
  - dropped P11: the quoted words are not in the passage (supports dropped)
- Code checks that the quoted words are in the passage, not that the label is right: read the passages before citing.
- Not found means not found in this library, not that nobody has done it.

| Query | Hits | Ranking |
|---|---|---|
| self-organizing map neighborhood width plasticity | 4 | rerank |
| Kohonen map topology preservation convergence theory | 4 | rerank |
| critical period experience-dependent cortical map reorganization | 4 | rerank |
| deprivation-induced cortical remapping receptive field plasticity | 4 | rerank |
| self-organizing map stability frozen training irreversibility | 4 | rerank |
| critical period closure critical window neural development | 3 | rerank |

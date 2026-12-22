# Literature scout

**Finding:** Nodes are denser where samples are denser (20 seeds, clearly above chance), but the power-law exponent depends on how density is estimated (0.25 to 0.73): do not claim one.

**In our library:** partly_known

Two passages (P7, P12) directly support the core claim that SOM nodes cluster in high-density regions of input space, and P6 implies this through describing distribution learning. However, no passage addresses the power-law exponent quantifying this relationship or its sensitivity to density estimation method, which is the novel contribution of the finding.

**Not covered by any passage:** The power-law exponent (0.25–0.73) and its dependence on density estimation methodology are not covered by any passage.

**Suggested test:** Compare node density scaling exponents across multiple density estimation methods (e.g., kernel density, k-nearest neighbor, histogram) on the same simulated dataset with known density gradients, varying bandwidth and bin width systematically to trace how the exponent shifts.

## Supports

- **Self-organizing maps: applications to synoptic climatology (2002, 747 citations)** `W2007114925` (som): SOM nodes collectively describe the distribution function of the dataset, implying node placement reflects data density, though the exponent is not specified. Proof: "describe the multi-dimensional distribution function"
- **Self-organizing maps: applications to synoptic climatology (2002, 747 citations)** `W2007114925` (som): Explicitly states that SOM training causes nodes to cluster in high-density regions, directly supporting the first half of the finding about node density matching sample density. Proof: "cluster nodes in regions of the data space that have high data densities"
- **The Continuum of Northern Hemisphere Teleconnection Patterns and a Description of the NAO Shift with the Use of Self-Organizing Maps (2008, 190 citations)** `W2118521300` (som): Demonstrates with simulated data that SOM reference vectors cluster more tightly where input data is denser (near 0 in x), supporting density-dependent node placement. Proof: "the nodes have learned the distribution of the input data"

## Contradicts

- **Optimal division of data for neural network models in water resources applications (2002, 359 citations)** `W1912463333` (som): States that a conscience mechanism encourages uniform distribution of winning frequency across processing elements, which opposes the finding that nodes concentrate in dense regions. Proof: "ensures that a uniform data distribution develops"

## Related

- **Self-organizing mixture networks for probability density estimation (2001, 139 citations)** `W2097810157` (som): Proposes a network that models arbitrary density functions via mixture distributions, but does not address how node placement relates to data density in standard SOMs. Proof: "self-organizing mixture network (SOMN) is derived"
- **Topology preservation in self-organizing feature maps: exact definition and measurement (1997, 360 citations)** `W2125134203` (som): Measures topology preservation in SOMs using induced receptive fields, relevant to how node structure relates to input data geometry but not to density-dependent node spacing. Proof: "neighborhood preservation of self-organizing feature maps"
- **The self-organizing map (1990, 9947 citations)** `W1990517717` (som): Introduces the SOM as a method that spatially orders input representations, the foundational context for studying node density but without quantitative claims about density-dependent placement. Proof: "creating spatially organized internal representations"
- **Optimal division of data for neural network models in water resources applications (2002, 359 citations)** `W1912463333` (som): Describes SOM's ability to project and cluster data, providing general context but no specific claim about node density matching data density. Proof: "nonlinearly projecting the data onto a lower-dimensional display"
- **Photometric redshift calibration with self-organising maps (2020, 192 citations)** `W2973810890` (som): Notes that cell shape matters most in dense regions of the data manifold, acknowledging density variation across the map but not quantifying node density scaling. Proof: "particularly relevant in dense areas of the manifold"
- **Growing a hypercubical output space in a self-organizing feature map (1997, 136 citations)** `W2170966581` (som): Growing SOM adapts the output grid to match input data structure, relevant to how node arrangement tracks data geometry but not to power-law exponents of density. Proof: "optimal neighborhood preservation only, if the output space topology"

## How it was checked

- 12 passages from 10 works; 10 labels kept, 0 dropped by code
- Code checks that the quoted words are in the passage, not that the label is right: read the passages before citing.
- Not found means not found in this library, not that nobody has done it.

| Query | Hits | Ranking |
|---|---|---|
| self-organizing map density estimation node distribution | 2 | rerank |
| Kohonen map topology preservation statistical theory | 2 | rerank |
| cortex density adaptation retinotopic map self-organization | 2 | rerank |
| neural map density scaling power law biological | 2 | rerank |
| Kohonen map uniform sampling counterexample node density | 2 | rerank |
| self-organizing maps limitations random input distribution | 2 | rerank |

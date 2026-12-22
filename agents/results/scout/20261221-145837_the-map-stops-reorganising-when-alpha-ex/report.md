# Literature scout

**Finding:** The map stops reorganising when alpha * exp(-1/(2 sigma^2)), the pull on an adjacent node per step, falls below about 0.008, on iris, wine and breast cancer.

**In our library:** partly_known (but no supporting passage passed the check: do not rely on this)

Several passages describe the SOM neighborhood function (P14 gives the formula alpha * exp(-||r||^2/2sigma^2)) and the standard practice of decreasing both alpha and sigma over training, but none identifies a specific numerical threshold at which reorganization effectively stops. Kohonen (P2) says the learning rate should fall to around 0.02 or less in the convergence phase, and P14 warns against reducing sigma too far, but neither frames these as a stopping criterion for map reorganization. The finding's specific threshold of 0.008 for the product alpha * exp(-1/(2 sigma^2)) is not directly addressed.

**Not covered by any passage:** No passage reports a specific numerical threshold on the neighborhood function (or its components) below which the SOM map effectively stops reorganizing, nor does any passage test this stopping criterion across multiple standard UCI datasets.

**Suggested test:** Track the value of alpha * exp(-1/(2 sigma^2)) per iteration during SOM training on iris, wine, and breast cancer data, and measure topographic error or quantization error to confirm whether the map stabilizes precisely when this quantity crosses ~0.008, compared against varying sigma independently while holding alpha fixed.

## Supports

- none

## Contradicts

- none

## Related

- **Self-Organizing Maps, 3rd edition (Kohonen) (2001)** `PDF-self-organizing-maps-3rd-edition-kohonen` (books): Kohonen's batch-map algorithm avoids convergence problems because it uses no explicit learning-rate parameter and shrinks its neighborhood set instead. Proof: "no learning-rate parameter; therefore it has no convergence problems"
- **Topology preservation in self-organizing feature maps: exact definition and measurement (1997, 360 citations)** `W2125134203` (som): Topology preservation can be measured by a topographic function derived from induced receptive fields, but it is lost when dimensional conflict occurs. Proof: "if a dimensional conflict arises this property is lost"
- **Topographic Receptive Fields and Patterned Lateral Interaction in a Self-Organizing Model of the Primary Visual Cortex (1997, 125 citations)** `W2166916501` (kohonen_in_biology): A self-organizing model in visual cortex shows that lateral connections develop alongside receptive fields through a Hebbian mechanism. Proof: "simultaneous and cooperative development of topographic receptive fields and lateral interactions"
- **Self-Organizing Maps, 3rd edition (Kohonen) (2001)** `PDF-self-organizing-maps-3rd-edition-kohonen` (books): Kohonen describes the converged state of SOM weight vectors and boundary contraction effects during the self-organizing process. Proof: "units have clearly become sensitized to different domains of input vectors"
- **Quantitative metabolic profiles of tomato flesh and seeds during fruit development: complementary analysis with ANN and PCA (2007, 141 citations)** `W2081136069` (kohonen_in_biology): A metabolomics study uses a Gaussian neighborhood kernel with Kohonen-recommended iteration counts for SOM training. Proof: "the neighborhood kernel was described in terms of a Gaussian function"
- **Growing a hypercubical output space in a self-organizing feature map (1997, 136 citations)** `W2170966581` (som): A growing SOM adapts its output grid so that neighborhood preservation is optimal only when output topology matches data structure. Proof: "optimal neighborhood preservation only, if the output space topology roughly matches"
- **Informatics for Unveiling Hidden Genome Signatures (2003, 295 citations)** `W2106104287` (kohonen_in_biology): Describes SOM as an unsupervised method projecting high-dimensional data onto a 2D array, using batch learning with PCA initialization. Proof: "nonlinear projection from the high-dimensional space of input data"
- **Optimal division of data for neural network models in water resources applications (2002, 359 citations)** `W1912463333` (som): Describes the standard SOM update rule with a time-variable neighborhood set and scalar learning rate. Proof: "all PEs within the winner's neighborhood set will have their weights updated"

## How it was checked

- 14 passages from 12 works; 8 labels kept, 4 dropped by code
  - dropped P2: the quoted words are not in the passage (related dropped)
  - dropped P6: the quoted words are not in the passage (related dropped)
  - dropped P7: the quoted words are not in the passage (related dropped)
  - dropped P14: the quoted words are not in the passage (related dropped)
- Code checks that the quoted words are in the passage, not that the label is right: read the passages before citing.
- Not found means not found in this library, not that nobody has done it.

| Query | Hits | Ranking |
|---|---|---|
| self-organizing map neighborhood size convergence threshold | 4 | rerank |
| Kohonen map ordering phase transition learning rate | 4 | rerank |
| critique self-organizing map topology preservation claims | 4 | rerank |
| Hebbian learning cortical map formation lateral connections | 4 | rerank |
| Kohonen algorithm contraction fixed point stability theory | 4 | rerank |
| retinotopic map development competitive Hebbian rule plasticity | 4 | rerank |

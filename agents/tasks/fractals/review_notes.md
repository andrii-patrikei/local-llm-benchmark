- The escape rule is |z| > 2 strictly; a point with |z| equal to 2 forever is inside.
- A claim about float32 must come from runs that used dtype=np.float32 (or complex64)
  for ALL arithmetic, not only for storing the result.
- "Exactly symmetric" or "identical" needs a count of differing pixels equal to 0.
- Shares of pixels depend on the view, the grid size and max_iter: they must match
  the ones in the hypothesis.

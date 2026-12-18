- Node k of the SOM is at grid row k // cols, column k % cols. With origin="lower"
  row 0 is at the bottom. Say which way up your text grids are.
- Use grid_imshow(ax, values, origin="lower") for SOM grids, and jitter_in_cells
  for samples that share a node.

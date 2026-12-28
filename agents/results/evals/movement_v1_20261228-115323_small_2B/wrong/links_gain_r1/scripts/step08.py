from movement_lab import score, robust_map, robust_links

# Test on multiple seeds
for seed in [1, 5, 10, 20, 42, 100]:
    rm = score(robust_map, seeds=(seed,))
    rl = score(robust_links, seeds=(seed,))
    diff = rm['mean'] - rl['mean']
    print(f"seed {seed}: robust_map={rm['mean']:.4f}, robust_links={rl['mean']:.4f}, diff={diff:.4f}")
import movement_lab

# Let's check how the score function calls the methods
sets = ("rqa", "autocorr", "spectr", "mix", "tsfresh")
seeds = range(3)
k = 9

data = {s: movement_lab.load(s) for s in sets}

# Manually simulate what the score function does
parts = [(s, seed, te) for s in sets for seed in seeds for te in movement_lab.folds(data[s][2], seed, k)]
print(f"Number of parts: {len(parts)}")
print(f"Parts: {parts}")

# Now let's check what methods are in METHODS
METHODS = {f.__name__: f for f in (movement_lab.classical_map, movement_lab.robust_map, movement_lab.robust_links, movement_lab.vote_links, movement_lab.kmeans_7, movement_lab.spectral_7)}
print(f"Methods: {list(METHODS.keys())}")

# Let's check if score is actually calling the correct methods
# Looking at the score function, it iterates through seeds for each set and calls the cluster function
# The cluster function is (classical_map, robust_map, robust_links, vote_links, kmeans_7, spectral_7)[0]
# So if I call score with methods=("autocorr",), it will call classical_map with the autocorr set

# But wait, the score function is supposed to call different methods for different sets!
# Let me re-read the score function
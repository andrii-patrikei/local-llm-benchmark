from som_lab import load_iris, train_som, evaluate, train_many, evaluate_many, node_species
import numpy as np

# Baseline: current setup (all 4 features)
X, Xz, y = load_iris()
print("X shape:", Xz.shape)
print("y:", y)

W, info = train_som(Xz, seed=42)
print("W shape:", W.shape)
print("Info keys:", info.keys())
print("QE trace (first 10):", info["qe_trace"][:10])

m = evaluate(Xz, W, y, 8, 5)
print("Baseline metrics (seed 42):", m)

expected = {"qe": 0.3706, "te": 0.0267, "nodes_used": 35, "purity": 0.9667}
print("Matches baseline:", round(m["qe"], 4) == expected["qe"] and 
          round(m["te"], 4) == expected["te"] and 
          m["nodes_used"] == expected["nodes_used"] and 
          round(m["purity"], 4) == expected["purity"])
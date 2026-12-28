import numpy as np
from som_lab import load_iris, train_som

# Baseline: 10,000 steps, init="data", seed 42
print("Starting baseline training...")
baseline_W, baseline_info = train_som(
    load_iris(),
    rows=8, cols=5,
    steps=10000,
    alpha=(0.5, 0.01),
    sigma=(3.0, 0.5),
    seed=42,
    init="data",
    init_scale=0.05,
    record_every=0
)
print(f"Baseline QE: {evaluate(load_iris(), baseline_W, load_iris().y, 8, 5)['qe']}")

# Second approach: 20,000 steps from start (alpha=0.01, sigma=0.5)
print("Starting second training...")
second_W, second_info = train_som(
    load_iris(),
    rows=8, cols=5,
    steps=20000,
    alpha=(0.01, 0.01),
    sigma=(0.5, 0.5),
    seed=42,
    init="data",
    init_scale=0.05,
    record_every=0
)
print(f"Second QE: {evaluate(load_iris(), second_W, load_iris().y, 8, 5)['qe']}")
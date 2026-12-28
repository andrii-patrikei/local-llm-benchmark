import som_lab

# Baseline: 10,000 steps, init="data", seed 42
baseline_W, baseline_info = som_lab.train_som(
    som_lab.load_iris(),
    rows=8, cols=5,
    steps=10000,
    alpha=(0.5, 0.01),
    sigma=(3.0, 0.5),
    seed=42,
    init="data",
    init_scale=0.05,
    record_every=0
)
print(f"Baseline QE: {som_lab.evaluate(som_lab.load_iris(), baseline_W, som_lab.load_iris().y, 8, 5)['qe']}")

# Second approach: 20,000 steps from start (alpha=0.01, sigma=0.5)
second_W, second_info = som_lab.train_som(
    som_lab.load_iris(),
    rows=8, cols=5,
    steps=20000,
    alpha=(0.01, 0.01),
    sigma=(0.5, 0.5),
    seed=42,
    init="data",
    init_scale=0.05,
    record_every=0
)
print(f"Second QE: {som_lab.evaluate(som_lab.load_iris(), second_W, som_lab.load_iris().y, 8, 5)['qe']}")
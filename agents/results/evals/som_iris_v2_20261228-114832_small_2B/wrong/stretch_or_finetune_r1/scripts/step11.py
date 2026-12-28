import numpy as np
import os
from som_lab import load_iris, train_som
import importlib

# Use explicit path
som_lab_path = "~/LLMs/local-llm-benchmark/agents/results/evals/som_iris_v2_20261228-114832_small_2B/som_lab.py"
print("Loading from:", som_lab_path)

som_lab = importlib.import_module("som_lab")
print("som_lab loaded")

# Baseline: 10,000 steps, init="data", seed 42
print("Starting baseline training...")
baseline_W, baseline_info = som_lab.train_som(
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
baseline_qe = som_lab.evaluate(load_iris(), baseline_W, load_iris().y, 8, 5)['qe']
print(f"Baseline QE: {baseline_qe}")

# Second approach: 20,000 steps from start (alpha=0.01, sigma=0.5)
print("Starting second training...")
second_W, second_info = som_lab.train_som(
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
second_qe = som_lab.evaluate(load_iris(), second_W, load_iris().y, 8, 5)['qe']
print(f"Second QE: {second_qe}")
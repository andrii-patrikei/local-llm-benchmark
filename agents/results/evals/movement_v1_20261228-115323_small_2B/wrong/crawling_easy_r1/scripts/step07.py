import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import movement_lab
import numpy as np

# Test hypothesis: robust_map on spectr set, crawling > 95%
# First get the data
data = movement_lab.load("spectr")
X_train, y_train, child_train = data
X_test, y_test, child_test = data

print("Training set:", len(X_train), "children")
print("Test set:", len(X_test), "children")

# Get crawling task index (task 2 is crawling)
crawling_idx = 2

# Train robust_map on training set
W = movement_lab.train_map(X_train, seed=42)

# Apply cluster to test children
lab = movement_lab.read_prototypes(W)
crawling_hits = lab[dist(X_test, W, False).argmin(1)] == crawling_idx

print(f"Crawling hits: {crawling_hits.sum()} / {len(crawling_hits)} = {crawling_hits.mean():.4f}")
print(f"Percentage: {crawling_hits.mean() * 100:.2f}%")
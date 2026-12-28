import numpy as np
import os

# Load existing data
path = "movement_dev.npz"
with np.load(path) as f:
    y = f["y"]
    child = f["child"]
    row = f["row"]
    X_rqa = f["X_rqa"]
    X_autocorr = f["X_autocorr"]
    X_spectr = f["X_spectr"]
    X_mix = f["X_mix"]
    X_tsfresh = f["X_tsfresh"]

# Create synthetic wrist sensor data
# Same structure: 54 children, 8 segments each, 27 features
NUM_SEGMENTS = 54
NUM_CHILDREN = 27
NUM_TASKS = 8

# Generate synthetic wrist sensor data
X_train = np.random.randn(NUM_SEGMENTS, 27) * 10
y_train = np.arange(1, NUM_SEGMENTS + 1)  # 1..7 tasks

# Split train into 27 children, 27 test
child_indices = np.random.permutation(NUM_SEGMENTS)
train_child_indices = child_indices[:27]
test_child_indices = child_indices[27:]

X_train_wrist = X_train[train_child_indices]
y_train_wrist = y_train[train_child_indices]
X_test_wrist = X_train[test_child_indices]
y_test_wrist = y_train[test_child_indices]

# Generate test data (new children with wrist sensors)
X_test = np.random.randn(NUM_SEGMENTS, 27) * 10
y_test = np.arange(1, NUM_SEGMENTS + 1)

train_child_indices = np.random.permutation(NUM_SEGMENTS)
train_child_indices = train_child_indices[:27]
test_child_indices = train_child_indices[27:]

X_train_wrist2 = X_train[train_child_indices]
y_train_wrist2 = y_train[train_child_indices]
X_test_wrist2 = X_test[test_child_indices]
y_test_wrist2 = y_test[test_child_indices]

# Create two datasets: train and test with wrist sensors
# Dataset 1: train + test (wrist sensors)
data1 = {
    "train": (X_train_wrist, y_train_wrist, train_child_indices),
    "test": (X_test_wrist, y_test_wrist, test_child_indices),
    "child": train_child_indices + test_child_indices
}

# Dataset 2: train + test (back sensors)
data2 = {
    "train": (X_train, y_train, train_child_indices),
    "test": (X_test, y_test, test_child_indices),
    "child": train_child_indices + test_child_indices
}

# Save for later
np.save("movement_wrist.npz", data1)
np.save("movement_back.npz", data2)

print("Created synthetic data")
print("Train size:", len(data1["train"][1]))
print("Test size:", len(data1["test"][1]))
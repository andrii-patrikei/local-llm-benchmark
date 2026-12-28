# Create synthetic data with wrist sensors for comparison
import numpy as np
import os

# Load existing data (lower back sensors)
path = "movement_dev.npz"
with np.load(path) as f:
    train_data = f["X_train"], f["y_train"], f["child_train"]
    test_data = f["X_test"], f["y_test"], f["child_test"]

# Create synthetic wrist sensor data (same structure but different "sensor type")
# Each segment has 27 features, same as train data
NUM_SEGMENTS = 54
NUM_CHILDREN = NUM_SEGMENTS // 2  # 27 children
NUM_TASKS = 7

# Generate synthetic wrist sensor data
# Same feature distribution but we'll simulate "wrist" version
X_train = np.random.randn(NUM_SEGMENTS, 27) * 10
y_train = np.arange(1, NUM_SEGMENTS + 1)  # 1..7 tasks

# Split train into 27 children, 27 test
child_indices = np.random.permutation(NUM_CHILDREN)
train_child_indices = child_indices[:27]
test_child_indices = child_indices[27:]

X_train_wrist = X_train[train_child_indices]
y_train_wrist = y_train[train_child_indices]
X_test_wrist = X_train[test_child_indices]
y_test_wrist = y_train[test_child_indices]

# Generate test data (new children with wrist sensors)
X_test = np.random.randn(NUM_SEGMENTS, 27) * 10
y_test = np.arange(1, NUM_SEGMENTS + 1)

# Split into 27 train, 27 test
train_child_indices = np.random.permutation(NUM_CHILDREN)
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
data1_path = "movement_wrist.npz"
data2_path = "movement_back.npz"

np.save(data1_path, data1)
np.save(data2_path, data2)

print("Created synthetic data with wrist sensors")
print("Train size:", len(data1["train"][1]))
print("Test size:", len(data1["test"][1]))

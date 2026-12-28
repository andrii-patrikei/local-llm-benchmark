import movement_lab
import numpy as np

# Test hits function directly
X, y, child = movement_lab.load('rqa')
print("X shape:", X.shape)
print("y shape:", y.shape)

# Test hits with simple data
gtr = [0, 0, 0]
gte = [0, 0, 0]
ytr = [0, 1, 2]
yte = [0, 1, 2]

result = movement_lab.hits(gtr, gte, ytr, yte)
print("hits result:", result)
print("type:", type(result))

# Test name_groups function
groups = [0, 0, 0, 0, 1, 1, 1]
y = [0, 1, 2, 3, 4, 5, 6]
result = movement_lab.name_groups(groups, y)
print("name_groups result:", result)
print("type:", type(result))
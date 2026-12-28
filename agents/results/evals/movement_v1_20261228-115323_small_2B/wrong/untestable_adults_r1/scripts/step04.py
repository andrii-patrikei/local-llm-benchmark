import movement_lab

# Test hits function directly
X, y, child = movement_lab.load('rqa')
print("X shape:", X.shape)
print("y shape:", y.shape)
print("child:", child)

# Test hits with simple data
gtr = [0, 0, 0]
gte = [0, 0, 0]
ytr = [0, 1, 2]
yte = [0, 1, 2]

result = movement_lab.hits(gtr, gte, ytr, yte)
print("hits result:", result, type(result))
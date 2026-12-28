import movement_lab
X, y, child = movement_lab.load("rqa")
result_100 = movement_lab.robust_links(X, y, seed=1, passes=100)
result_1000 = movement_lab.robust_links(X, y, seed=1, passes=1000)
print("passes=100:", result_100)
print("passes=1000:", result_1000)
print("Difference:", result_1000 - result_100)
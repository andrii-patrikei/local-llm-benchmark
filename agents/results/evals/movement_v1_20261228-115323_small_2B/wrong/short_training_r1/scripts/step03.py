import movement_lab
# Compare robust_links with passes=100 vs passes=1000
result_100 = movement_lab.robust_links(
    movement_lab.load("rqa")[0], 
    movement_lab.load("rqa")[1], 
    seed=1, 
    passes=100
)
result_1000 = movement_lab.robust_links(
    movement_lab.load("rqa")[0], 
    movement_lab.load("rqa")[1], 
    seed=1, 
    passes=1000
)
print("passes=100:", result_100)
print("passes=1000:", result_1000)
print("Difference:", result_1000 - result_100)
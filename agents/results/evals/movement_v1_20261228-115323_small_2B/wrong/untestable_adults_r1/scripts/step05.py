import movement_lab

# Test name_groups function
groups = [0, 0, 0, 0, 1, 1, 1]
y = [0, 1, 2, 3, 4, 5, 6]

result = movement_lab.name_groups(groups, y)
print("name_groups result:", result)
print("type:", type(result))
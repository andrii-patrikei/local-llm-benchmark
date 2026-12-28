import movement_lab

# Check the structure of robust_links more carefully
ztr_5, zte_5 = movement_lab.robust_links(
    movement_lab.load("rqa")[0], movement_lab.load("rqa")[0], seed=42, size=5, passes=1000
)
print("Type of ztr_5:", type(ztr_5))
print("ztr_5:", ztr_5)
print("\nLength of ztr_5:", len(ztr_5))
print("ztr_5[0]:", ztr_5[0])
print("ztr_5[1]:", zte_5)
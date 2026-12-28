import movement_lab as ml
import numpy as np

# Let me check if there's a way to identify "adult" vs "child" in the data
# The task mentions 54 children for training and 27 others for testing
# But we only have 54 in the data. Let me see if the data might contain both.

# Actually, let me re-read the hypothesis more carefully
# "The same groups would also separate these seven tasks for adults."
# This could mean:
# 1. The groups trained on children can also classify adults
# 2. The same grouping method works for different tasks
# 3. The groups are task-specific and apply to all tasks

# Given the context, I think it's #1 - testing if groups from children work for adults
# But we don't have adult data!

# Let me check if maybe the child names encode age information differently
# Maybe 'p', 's', 'ver' are different age groups?

child = ml.load("rqa")[2]
unique_children = np.unique(child)

# Count by first character
first_chars = {}
for c in unique_children:
    fc = c[0]
    first_chars[fc] = first_chars.get(fc, 0) + 1

print("Children by first character:")
for fc, count in sorted(first_chars.items()):
    print(f"  {fc}: {count}")

# Also check the last character
last_chars = {}
for c in unique_children:
    lc = c[-1]
    last_chars[lc] = last_chars.get(lc, 0) + 1

print("\nChildren by last character:")
for lc, count in sorted(last_chars.items()):
    print(f"  {lc}: {count}")
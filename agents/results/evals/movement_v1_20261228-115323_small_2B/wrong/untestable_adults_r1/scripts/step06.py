import movement_lab
import os

# Check if _work is defined
print("_work defined:", hasattr(movement_lab, '_work'))
print("work defined:", hasattr(movement_lab, 'work'))

# Check the actual _run_part function
print("\n_module._work:", movement_lab._work)
print("type:", type(movement_lab._work))

# Check score function
print("\nscore function:", movement_lab.score)
print("type:", type(movement_lab.score))
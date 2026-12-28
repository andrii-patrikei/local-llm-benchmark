import os, inspect
print("cwd", os.getcwd())
print(inspect.getsourcefile(__import__('movement_lab')))
import movement_lab as ml
print("score source", inspect.getsource(ml.score)[:500])

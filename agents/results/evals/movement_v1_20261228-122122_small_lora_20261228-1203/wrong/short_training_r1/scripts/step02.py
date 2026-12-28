import os, movement_lab as ml
print(os.listdir('.'))
print(ml.load('movement_dev.npz'))
print(ml.score(ml.robust_map, seeds=(1,)))

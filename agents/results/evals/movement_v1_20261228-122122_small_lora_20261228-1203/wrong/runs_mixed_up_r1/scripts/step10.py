import os, sys
print(os.getcwd())
print([f for f in os.listdir('.') if not f.startswith('.')])
import movement_lab as ml
print(ml.__file__)
import numpy as np
TASKS = {1: "shuttle run", 2: "crawling", 3: "cone shuffle run", 4: "ring collection run", 5: "position change drill", 6: "hoops passing", 7: "bench jumping"}
X,y,child=ml.load('autocorr')
print("n", len(X), "tasks", TASKS)
print("first 10 X", X[:10])
print("first 10 y", y[:10])
print("first 10 child", child[:10])
tr, te = np.arange(432), np.arange(432)
Ztr, Zte = ml.standardize(X[tr], X[te])
lab1, lab2 = ml.robust_links(Ztr, Zte, 0)
gtr, gte = lab1[dist(Ztr, lab1, False).argmin(1)], lab2[dist(Zte, lab1, False).argmin(1)]
train_task = np.array([TASKS[i] for i in range(len(gtr))])
test_task = np.array([TASKS[i] for i in range(len(gte))])
frac_train = np.mean((train_task == 2)|(train_task == 3)|(train_task == 4))
frac_test = np.mean((test_task == 2)|(test_task == 3)|(test_task == 4))
print("frac_train", frac_train)
print("frac_test", frac_test)
print("frac_both", np.mean((train_task == 2)|(train_task == 3)|(train_task == 4) & (test_task == 2)|(test_task == 3)|(test_task == 4)))

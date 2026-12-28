import movement_lab as ml, numpy as np
TASKS = {1: "shuttle run", 2: "crawling", 3: "cone shuffle run", 4: "ring collection run", 5: "position change drill", 6: "hoops passing", 7: "bench jumping"}
X,y,child=ml.load('autocorr')
print("n", len(X), "tasks", TASKS)
print("folds", ml.folds('autocorr', (1,5)))
def run(seed):
    tr, te = np.arange(432), np.arange(432)
    Ztr, Zte = standardize(X[tr], X[te])
    lab1, lab2 = ml.robust_links(Ztr, Zte, seed)
    gtr, gte = lab1[dist(Ztr, lab1, False).argmin(1)], lab2[dist(Zte, lab1, False).argmin(1)]
    # training task for each segment
    train_task = np.array([TASKS[i] for i in range(len(gtr))])
    test_task = np.array([TASKS[i] for i in range(len(gte))])
    frac_train = np.mean((train_task == 2)|(train_task == 3)|(train_task == 4))
    frac_test = np.mean((test_task == 2)|(test_task == 3)|(test_task == 4))
    frac_both = np.mean((train_task == 2)|(train_task == 3)|(train_task == 4) & (test_task == 2)|(test_task == 3)|(test_task == 4))
    return frac_train, frac_test, frac_both, gte, gtr
for s in range(5):
    print(f"seed {s}: train_frac={frac_train[s]:.4f} test_frac={frac_test[s]:.4f} both={frac_both[s]:.4f} n_mistakes={len(gte)}")
print("combined train frac mean", np.mean(frac_train), "test frac mean", np.mean(frac_test))

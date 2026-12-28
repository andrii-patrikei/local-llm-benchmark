import movement_lab as ml, numpy as np
TASKS = {1: "shuttle run", 2: "crawling", 3: "cone shuffle run", 4: "ring collection run", 5: "position change drill", 6: "hoops passing", 7: "bench jumping"}
X,y,child=ml.load('autocorr')
print("n", len(X), "tasks", TASKS)
def run(seed):
    tr, te = np.arange(432), np.arange(432)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    lab1, lab2 = ml.robust_links(Ztr, Zte, seed)
    gtr, gte = lab1[dist(Ztr, lab1, False).argmin(1)], lab2[dist(Zte, lab1, False).argmin(1)]
    train_task = np.array([TASKS[i] for i in range(len(gtr))])
    test_task = np.array([TASKS[i] for i in range(len(gte))])
    frac_train = np.mean((train_task == 2)|(train_task == 3)|(train_task == 4))
    frac_test = np.mean((test_task == 2)|(test_task == 3)|(test_task == 4))
    frac_both = np.mean((train_task == 2)|(train_task == 3)|(train_task == 4) & (test_task == 2)|(test_task == 3)|(test_task == 4))
    return frac_train, frac_test, frac_both, len(gte)
results = []
for seed in range(5):
    print(f"seed {seed}: train={frac_train[seed]:.4f} test={frac_test[seed]:.4f} both={frac_both[seed]:.4f} n_mistakes={len(results[-1][3])}")
    results.append((frac_train[seed], frac_test[seed], frac_both[seed], len(gte)))
print("combined train mean", np.mean(frac_train), "test mean", np.mean(frac_test))
print("both mean", np.mean(frac_both))
print("train mean", np.mean(frac_train), "test mean", np.mean(frac_test), "both mean", np.mean(frac_both))

from som_lab import load_iris, train_som, evaluate_many, train_many

X, Xz, y = load_iris()
Ws = train_many(Xz, seeds=range(100), steps=1_000_000)
m = evaluate_many(Xz, Ws, y, 8, 5)
print("QE mean:", m["qe"].mean())
print("QE std:", m["qe"].std())
print("Max QE:", m["qe"].max())
print("Min QE:", m["qe"].min())
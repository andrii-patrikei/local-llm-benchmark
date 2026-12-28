from som_lab import load_iris, train_som, evaluate_many, train_many

X, Xz, y = load_iris()
Ws = train_many(Xz, seeds=range(20), steps=5_000_000)
m = evaluate_many(Xz, Ws, y, 8, 5)
print("QE mean over seeds 0-19 with 5M steps:", m["qe"].mean())
print("Std:", m["qe"].std())
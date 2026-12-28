from som_lab import load_iris, train_som, evaluate_many, train_many

X, Xz, y = load_iris()
Ws = train_many(Xz, seeds=range(20), steps=1_000_000)
m = evaluate_many(Xz, Ws, y, 8, 5)
print("QE values for seeds 0-19:")
for i in range(20):
    print(f"  seed {i}: {m['qe'][i]:.6f}")
print("Mean QE over seeds 0-19:", m["qe"].mean())
print("Std QE over seeds 0-19:", m["qe"].std())
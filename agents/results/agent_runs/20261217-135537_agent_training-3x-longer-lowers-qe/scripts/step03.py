from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()
lower = 0
for s in range(5):
    q1 = evaluate(Xz, train_som(Xz, seed=s)[0], y, 8, 5)['qe']
    q3 = evaluate(Xz, train_som(Xz, steps=30000, seed=s)[0], y, 8, 5)['qe']
    lower += q3 < q1
    print(s, round(q1, 4), round(q3, 4))
print('lower in', lower, 'of 5')

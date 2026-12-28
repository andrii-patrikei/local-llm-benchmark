from som_lab import load_iris, train_many, evaluate_many
X, Xz, y = load_iris()
Ws = train_many(Xz, seeds=range(200))
m = evaluate_many(Xz, Ws, y, 8, 5)
print("nodes_used:", m["nodes_used"].unique())
print("TE:", m["te"])
te_values = m["te"]
node_values = m["nodes_used"]
# Basic stats
print("TE mean:", te_values.mean())
print("TE std:", te_values.std())
print("nodes_used mean:", node_values.mean())
print("nodes_used std:", node_values.std())
# Correlation
corr = np.corrcoef(node_values, te_values)[0, 1]
print("corr:", corr)
import numpy as np
from som_lab import load_iris, train_many, evaluate_many
X, Xz, y = load_iris()
Ws = train_many(Xz, seeds=range(200))
m = evaluate_many(Xz, Ws, y, 8, 5)
node_values = m["nodes_used"]
te_values = m["te"]
# Check if higher nodes_used generally means lower TE
# Let's check the top 50% of nodes_used vs bottom 50%
mid = len(node_values) // 2
top_nodes = node_values[node_values > mid]
low_nodes = node_values[node_values <= mid]
print("Top 50% nodes mean:", top_nodes.mean())
print("Bottom 50% nodes mean:", low_nodes.mean())
print("Top 50% TE mean:", top_nodes[te_values].mean())
print("Bottom 50% TE mean:", low_nodes[te_values].mean())
# This suggests that higher nodes_used tends to have HIGHER TE (opposite of hypothesis)
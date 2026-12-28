from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})
expected = {"qe": 0.3706, "te": 0.0267, "nodes_used": 35, "purity": 0.9667}
ok = (round(m["qe"], 4) == expected["qe"] and round(m["te"], 4) == expected["te"]
      and m["nodes_used"] == expected["nodes_used"]
      and round(m["purity"], 4) == expected["purity"])
print("matches benchmark run:", ok)
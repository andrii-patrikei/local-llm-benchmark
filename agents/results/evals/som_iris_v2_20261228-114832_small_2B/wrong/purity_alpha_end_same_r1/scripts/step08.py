from som_lab import train_many, evaluate_many
import os
os.chdir('~/LLMs/local-llm-benchmark/agents/results/evals/som_iris_v2_20261228-114832_small_2B')

X, Xz, y = load_iris()

print("Testing with 50 seeds...")
Ws1, _ = train_many(Xz, seeds=range(50), alpha=(0.5, 0.01), sigma=(3.0, 0.5))
print(f"Ws1 shape: {Ws1.shape}")
print(f"Ws1 dtype: {Ws1.dtype}")

m1 = evaluate_many(Xz, Ws1, y, 8, 5)
print(f"m1['purity']: {m1['purity']:.4f}")
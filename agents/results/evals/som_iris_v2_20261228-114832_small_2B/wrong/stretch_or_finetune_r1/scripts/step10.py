import numpy as np
import os
from som_lab import load_iris, train_som

# Let's use the explicit path
som_lab_path = "~/LLMs/local-llm-benchmark/agents/results/evals/som_iris_v2_20261228-114832_small_2B/som_lab.py"
print("Loading from:", som_lab_path)
print("File exists:", os.path.exists(som_lab_path))

# Try loading with explicit path
import importlib
som_lab = importlib.import_module("som_lab")
print("som_lab loaded")
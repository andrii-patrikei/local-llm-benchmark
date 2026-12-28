import numpy as np
from som_lab import load_iris, train_som

# Check som_core
try:
    import som_core
    print("som_core available, lib:", som_core.lib() is not None)
except ImportError:
    print("som_core not available")

# Try training with debug
print("Starting training...")
W, info = train_som(
    load_iris(),
    rows=8, cols=5,
    steps=10000,
    alpha=(0.5, 0.01),
    sigma=(3.0, 0.5),
    seed=42,
    init="data",
    init_scale=0.05,
    record_every=0
)
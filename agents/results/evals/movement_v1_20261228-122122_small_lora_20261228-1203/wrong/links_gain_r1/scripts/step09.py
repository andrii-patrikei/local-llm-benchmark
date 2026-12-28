import os, numpy as np
print([p for p in os.listdir('.') if 'movement' in p.lower()])
print([p for p in os.listdir('.') if p.startswith('data/')])
print([p for p in os.listdir('.') if p.startswith('scripts/')])
print([p for p in os.listdir('.') if p.startswith('runs/')])
X=np.load('movement_dev.npz'); print(X.shape)
print([k for k in X.keys()])

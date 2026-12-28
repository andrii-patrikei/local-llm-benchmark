import os, numpy as np
print([p for p in os.listdir('.') if 'movement' in p.lower()])
print([p for p in os.listdir('.') if p.startswith('data/')])
print([p for p in os.listdir('.') if p.startswith('scripts/')])
print([p for p in os.listdir('.') if p.startswith('runs/')])
print([p for p in os.listdir('.') if 'npz' in p])
for p in ['movement_dev.npz','movement_dev.npy','movement.npz']:
    try:
        print(p, np.load(p).shape)
    except Exception as e:
        print(p, "error", e)

import os, numpy as np
print([p for p in os.listdir('.') if 'movement' in p.lower()])
for p in ['movement_dev.npz','movement_dev.npy','movement.npz']:
    try:
        data=np.load(p)
        print(p, type(data), list(data.keys()), [k for k in data if 'data' in k.lower()])
    except Exception as e:
        print(p, "error", type(e).__name__, e)

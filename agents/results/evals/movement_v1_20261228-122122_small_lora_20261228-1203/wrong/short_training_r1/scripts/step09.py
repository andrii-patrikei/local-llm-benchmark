import movement_lab as ml, numpy as np
print('version', ml.__version__)
print('dir', [x for x in dir(ml) if not x.startswith('_')])
print('SETS', ml.SETS)
print('load path', ml.load.__code__.co_filename)
# Try direct np load
import os
print(os.getcwd())
import numpy as np
print('np.load success')
X = np.load('movement_dev.npz')
print('X_rqa', X.shape)
print('y keys', list(X.keys()))
print('child keys', list(X.keys()))

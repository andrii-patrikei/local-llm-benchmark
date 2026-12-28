import numpy as np
print([x for x in dir(np.meshgrid) if not x.startswith('_')])
print(np.meshgrid(np.linspace(-2.0,0.5,600), np.linspace(-1.25,1.25,600)))
print(np.meshgrid(np.linspace(-1.25,1.25,600), np.linspace(-2.0,0.5,600)))

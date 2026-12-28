import numpy as np, som_lab, inspect
print("som_core", som_lab.som_core)
if hasattr(som_lab.som_core, 'lib'):
    print("lib", som_lab.som_core.lib())
if hasattr(som_lab.som_core, 'schedule'):
    print("has schedule")
    print(inspect.getsource(som_lab.som_core.schedule)[:1000])
if hasattr(som_lab.som_core, 'steps'):
    print("has steps")
    print(inspect.getsource(som_lab.som_core.steps)[:2000])

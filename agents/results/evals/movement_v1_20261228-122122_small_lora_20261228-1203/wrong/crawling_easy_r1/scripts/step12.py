import movement_lab as ml, numpy as np
print([x for x in dir(ml) if 'som' in x.lower()])
import inspect, som_core
print(inspect.signature(som_core.robust))
print(inspect.signature(som_core.dist))
print(inspect.signature(som_core.pam))
print(inspect.signature(som_core.kmeans))
print([x for x in dir(som_core) if 'classical' in x.lower()])
print([x for x in dir(som_core) if 'read' in x.lower()])

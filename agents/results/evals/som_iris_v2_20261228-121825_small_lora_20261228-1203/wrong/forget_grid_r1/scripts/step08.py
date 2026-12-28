import os, som_lab
print("SOM_THREADS", os.environ.get("SOM_THREADS",""))
import inspect, som_lab
print(inspect.getsource(som_lab.train_many))
print(inspect.getsource(som_lab.train_som)[:500])

import inspect, som_lab
for f in (som_lab.schedule, som_lab.initial_weights, som_lab.train_som):
    print(inspect.getsource(f))
import inspect, movement_lab as ml
src = inspect.getsource(ml)
print(len(src))
print(src[:6000])
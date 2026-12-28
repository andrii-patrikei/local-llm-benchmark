import movement_lab as ml
import inspect
print([x for x in dir(ml) if not x.startswith('_')])
print(inspect.signature(ml.robust_map))
print(inspect.signature(ml.robust_links))

import movement_lab as ml
print(ml.train_map.__code__.co_varnames)
print(ml.train_map.__code__.co_names)
import inspect
print(inspect.signature(ml.train_map))
print(inspect.signature(ml.read_prototypes))
print(inspect.signature(ml.read_prototypes.__code__.co_varnames))
print(inspect.signature(ml.dist))
print(inspect.signature(ml.dist.__code__.co_varnames))

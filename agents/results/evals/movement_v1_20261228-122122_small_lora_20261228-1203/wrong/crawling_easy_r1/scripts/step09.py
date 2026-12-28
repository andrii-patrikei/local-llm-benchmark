import movement_lab as ml
print(type(ml.read_prototypes))
print(type(ml.read_prototypes(ml.load("spectr")[1], False)))
print([x for x in dir(ml) if 'read' in x.lower()])

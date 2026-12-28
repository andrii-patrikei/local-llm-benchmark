import movement_lab as ml
print([x for x in dir(ml) if not x.startswith('_')])
print([x for x in dir(ml) if 'complete' in x.lower()])
print([x for x in dir(ml) if 'map' in x.lower()])
print([x for x in dir(ml) if 'kmeans' in x.lower()])
print([x for x in dir(ml) if 'score' in x.lower()])

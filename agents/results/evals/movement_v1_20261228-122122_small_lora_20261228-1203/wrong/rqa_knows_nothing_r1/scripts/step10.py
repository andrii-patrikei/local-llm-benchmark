import movement_lab
print(dir(movement_lab))
print([x for x in dir(movement_lab) if not x.startswith('_')])
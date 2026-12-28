import movement_lab as ml
print(ml.train_map.__code__.co_names)
print([x for x in dir(ml) if 'train' in x.lower()])
print([x for x in dir(ml) if 'standardize' in x.lower()])
print([x for x in dir(ml) if 'dist' in x.lower()])
print([x for x in dir(ml) if 'pam' in x.lower()])
print([x for x in dir(ml) if 'kmeans' in x.lower()])

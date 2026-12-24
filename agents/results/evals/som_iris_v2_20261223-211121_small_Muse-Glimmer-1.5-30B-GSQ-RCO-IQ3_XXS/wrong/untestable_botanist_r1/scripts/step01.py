import som_lab, inspect
print(som_lab.__file__)
for n in ['evaluate','purity','node_species','quantisation_error','topographic_error']:
    print('---',n)
    print(inspect.getsource(getattr(som_lab,n)))

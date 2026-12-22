import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
species = np.array(y); names = sorted(set(y)); nmap = {n:i for i,n in enumerate(names)}

def run(rows, cols, seed):
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, steps=10000, seed=seed)
    ev = som_lab.evaluate(Xz, W, y, rows, cols)
    bmu = som_lab.node_species(Xz, W, y)
    counts = np.zeros((rows*cols, 3), dtype=int)
    for s, b in zip(species, bmu): counts[b, nmap[s]] += 1
    maj = np.argmax(counts, axis=1)
    match = maj[bmu] == np.array([nmap[s] for s in species])
    vv = (species != 'setosa')
    return ev['te'], ev['qe'], ev['purity'], match[vv].mean()

seeds = list(range(30))
te8, te10, qe8, qe10, pu8, pu10, sv8, sv10 = [],[],[],[],[],[],[],[]
for s in seeds:
    t,q,p,v = run(8,5,s);  te8.append(t); qe8.append(q); pu8.append(p); sv8.append(v)
    t,q,p,v = run(10,5,s); te10.append(t); qe10.append(q); pu10.append(p); sv10.append(v)
te8=np.array(te8); te10=np.array(te10); diff=te10-te8
print(f'8x5 : TE mean={te8.mean():.4f} sd={te8.std():.4f} range=[{te8.min():.4f},{te8.max():.4f}]')
print(f'10x5: TE mean={te10.mean():.4f} sd={te10.std():.4f} range=[{te10.min():.4f},{te10.max():.4f}]')
print(f'TE diff (10x5-8x5): mean={diff.mean():.4f} sd={diff.std():.4f}; wins10={int((diff<0).sum())} ties={int((diff==0).sum())} losses={int((diff>0).sum())}')
print(f'QE mean 8x5={np.mean(qe8):.4f}, 10x5={np.mean(qe10):.4f}')
print(f'purity mean 8x5={np.mean(pu8):.4f}, 10x5={np.mean(pu10):.4f}')
print(f'vv-sep mean 8x5={np.mean(sv8):.4f}, 10x5={np.mean(sv10):.4f}')
print(f'literal pred on seeds 0-29: 10x5 mean TE={te10.mean():.4f} < 0.0267? {te10.mean()<0.0267}')
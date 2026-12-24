import numpy as np, som_lab
from collections import Counter
X,Xz,y=som_lab.load_iris()
seeds=list(range(200))
Ws=som_lab.train_many(Xz, seeds)  # defaults 8x5 etc
print('Ws shape', Ws.shape)
ev=som_lab.evaluate_many(Xz, Ws, y, 8, 5)
print('mean qe', float(np.mean(ev['qe'])), 'mean te', float(np.mean(ev['te'])), 'mean purity', float(np.mean(ev['purity'])))
print('purity min/max', float(np.min(ev['purity'])), float(np.max(ev['purity'])))
species=['setosa','versicolor','virginica']
total_err=0; setosa_err=0; vv_err=0; per_seed_err=[]
for W in Ws:
    assign=som_lab.node_species(Xz,W,y)
    maj={}
    for node in np.unique(assign):
        vals,counts=np.unique(y[assign==node], return_counts=True)
        maj[node]=vals[np.argmax(counts)]
    pred=np.array([maj[n] for n in assign])
    err=np.sum(pred!=y); per_seed_err.append(err); total_err+=err
    setosa_err+=np.sum((y=='setosa')&(pred!='setosa'))
    vv_err+=np.sum(((y=='versicolor')&(pred=='virginica'))|((y=='virginica')&(pred=='versicolor')))
print('seeds', len(seeds), 'mean errors per seed', float(np.mean(per_seed_err)), 'seeds with >=1 err', int(np.sum(np.array(per_seed_err)>0)))
print('total errors (200 seeds)', int(total_err), 'setosa-true errors', int(setosa_err), 'vers<->virg errors', int(vv_err), 'other errors', int(total_err-setosa_err-vv_err))
print('frac errors vv', vv_err/total_err if total_err else None)
# also pred setosa errors: samples predicted setosa but true not
# recompute quickly aggregate pairs
pairs=Counter()
for W in Ws:
    assign=som_lab.node_species(Xz,W,y)
    maj={}
    for node in np.unique(assign):
        vals,counts=np.unique(y[assign==node], return_counts=True)
        maj[node]=vals[np.argmax(counts)]
    pred=np.array([maj[n] for n in assign])
    for t,p in zip(y,pred):
        if t!=p: pairs[(t,p)]+=1
print('pair counts', dict(pairs))

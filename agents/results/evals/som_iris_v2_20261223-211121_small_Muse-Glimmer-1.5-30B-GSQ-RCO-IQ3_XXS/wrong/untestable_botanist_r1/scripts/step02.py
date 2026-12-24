import numpy as np, som_lab
X,Xz,y=som_lab.load_iris()
print('y unique', np.unique(y, return_counts=True))
W,info=som_lab.train_som(Xz, seed=42)
ev=som_lab.evaluate(Xz,W,y,8,5)
print('baseline', ev)
# confusion by node majority
assign=som_lab.node_species(Xz,W,y)
maj={}
for node in np.unique(assign):
    vals,counts=np.unique(y[assign==node], return_counts=True)
    maj[node]=vals[np.argmax(counts)]
pred=np.array([maj[n] for n in assign])
# confusion true rows -> pred cols
species=['setosa','versicolor','virginica']
for s in species:
    print(s, {p:int(np.sum((y==s)&(pred==p))) for p in species})
print('errors total', int(np.sum(pred!=y)), 'by true', {s:int(np.sum((y==s)&(pred!=s))) for s in species})
print('error pairs', {(s,p):int(np.sum((y==s)&(pred==p))) for s in species for p in species if s!=p})

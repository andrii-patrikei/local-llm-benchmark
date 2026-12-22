import numpy as np, som_lab
# independent spearman via double-argsort (no ties expected) and tie-aware version
def sp_a(a,b):
    a=np.asarray(a); b=np.asarray(b)
    ra=np.empty(len(a)); rb=np.empty(len(b))
    ra[np.argsort(a)]=np.arange(len(a)); rb[np.argsort(b)]=np.arange(len(b))
    return float(np.corrcoef(ra,rb)[0,1])
def sp_tie(a,b):
    def rank(x):
        x=np.asarray(x,float); o=np.argsort(x,kind='stable'); r=np.empty(len(x))
        i=0
        while i<len(x):
            j=i
            while j+1<len(x) and x[o[j+1]]==x[o[i]]: j+=1
            r[o[i:j+1]]=(i+j)/2.0; i=j+1
        return r
    return float(np.corrcoef(rank(a),rank(b))[0,1])
print("tie test:", round(sp_tie([1,1,2],[1,2,3]),6), "expect 0.5 (ranks 1.5,1.5,3 vs 1,2,3 -> ", np.corrcoef([1.5,1.5,3],[1,2,3])[0,1], ")")

X, Xz, y = som_lab.load_iris()
vers=np.where(y=='versicolor')[0]; virg=np.where(y=='virginica')[0]
rows,cols=8,5
ties=0; diffs=[]
for seed in range(20):
    W,info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    bmu = som_lab.node_species(Xz, W, y)
    cv = np.array([bmu[vers]//cols, bmu[vers]%cols],float).mean(1)
    cg = np.array([bmu[virg]//cols, bmu[virg]%cols],float).mean(1)
    v = cg-cv
    grid=np.array([[k//cols,k%cols] for k in range(rows*cols)],float)
    proj=grid@v; petal=W[:,2]
    ties += (len(np.unique(proj))<40) + (len(np.unique(petal))<40)
    diffs.append(abs(sp_a(proj,petal)-sp_tie(proj,petal)))
print("tie occurrences across 20 seeds:", ties, "max impl diff:", max(diffs))
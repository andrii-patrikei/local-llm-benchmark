import som_lab, numpy as np, statistics as st
X, Xz, y = som_lab.load_iris()
def connected(nodes, cols=5):
    s=set(nodes); seen=set(); stack=[next(iter(s))]
    while stack:
        k=stack.pop()
        if k in seen: continue
        seen.add(k)
        r,c=divmod(k,cols)
        for nk in (k-cols, k+cols, k-1 if c>0 else None, k+1 if c<cols-1 else None):
            if nk in s and nk not in seen: stack.append(nk)
    return len(seen)==len(s)
seeds=list(range(1,31))
rows=[]
for s in seeds:
    Wr,_=som_lab.train_som(X,seed=s); Wz,_=som_lab.train_som(Xz,seed=s)
    br=som_lab.node_species(X,Wr,y); bz=som_lab.node_species(Xz,Wz,y)
    pr=som_lab.purity(som_lab.distances(X,Wr),y); pz=som_lab.purity(som_lab.distances(Xz,Wz),y)
    er=som_lab.evaluate(X,Wr,y,8,5); ez=som_lab.evaluate(Xz,Wz,y,8,5)
    # per-species purity (share of samples whose BMU majority == own species)
    def per_sp(bmu):
        out={}
        for sp in np.unique(y):
            m=y==sp; nodes=bmu[m]
            maj=[]
            for k in np.unique(nodes):
                sel=bmu==k; maj.append(np.bincount(np.unique(y[sel],return_inverse=True)[np.argmax(np.bincount(som_lab.node_species(X,Wr,y)[sel]==0)*0+1)] if False else 0)
            out[sp]=None
        return out
    # simpler: majority species per node computed directly from samples
    def sp_purity(bmu, yy):
        cnt={}
        for k in np.unique(bmu): cnt[k]=np.bincount(np.unique(yy[bmu==k],return_counts=True)[1],minlength=3).argmax()
        names=np.unique(yy)
        tot=0; corr=0
        for k in np.unique(bmu):
            m=(bmu==k); tot+=m.sum(); corr+=(yy[m]==names[cnt[k]]).sum()
        return corr/tot
    def sp_per_species(bmu, yy):
        out={}
        names=np.unique(yy)
        cnt={}
        for k in np.unique(bmu): cnt[k]=np.bincount(np.unique(yy[bmu==k],return_counts=True)[1],minlength=3).argmax()
        for sp in names:
            m=yy==sp; out[sp]=round((yy[m]==names[cnt[bmu[m]]]).mean(),4)
        return out
    ver_r=connected(np.unique(br[y=='versicolor'])); ver_z=connected(np.unique(bz[y=='versicolor']))
    rows.append(dict(s=s, te_r=er['te'], te_z=ez['te'], pu_r=er['purity'], pu_z=ez['purity'],
                     qe_r=er['qe'], qe_z=ez['qe'], nu_r=er['nodes_used'], nu_z=ez['nodes_used'],
                     spp_r=sp_per_species(br,y), spp_z=sp_per_species(bz,y), vr=ver_r, vz=ver_z))
dte=np.array([r['te_r']-r['te_z'] for r in rows]); dpu=np.array([r['pu_r']-r['pu_z'] for r in rows])
dq=np.array([r['qe_r']-r['qe_z'] for r in rows])
print("TE z %.4f raw %.4f dTE %.4f sd %.4f | raw>z %d raw<z %d tie %d"%(
    np.mean([r['te_z'] for r in rows]),np.mean([r['te_r'] for r in rows]),dte.mean(),dte.std(ddof=1),(dte>0).sum(),(dte<0).sum(),(dte==0).sum()))
print("Purity z %.4f raw %.4f dP %.4f sd %.4f | raw lower %d raw higher %d tie %d"%(
    np.mean([r['pu_z'] for r in rows]),np.mean([r['pu_r'] for r in rows]),dpu.mean(),dpu.std(ddof=1),(dpu<0).sum(),(dpu>0).sum(),(dpu==0).sum()))
print("QE z %.4f raw %.4f dQE %.4f"%(np.mean([r['qe_z'] for r in rows]),np.mean([r['qe_r'] for r in rows]),dq.mean()))
for sp in ('setosa','versicolor','virginica'):
    print("per-species purity %s: z %.4f raw %.4f"%(sp, np.mean([r['spp_z'][sp] for r in rows]), np.mean([r['spp_r'][sp] for r in rows])))
print("versicolor BMU nodes connected: z %d/30 raw %d/30"%(sum(r['vz'] for r in rows),sum(r['vr'] for r in rows)))
print("nodes used: z %.1f raw %.1f"%(np.mean([r['nu_z'] for r in rows]),np.mean([r['nu_r'] for r in rows])))
r42=[som_lab.evaluate(Xz,som_lab.train_som(Xz,seed=42)[0],y,8,5)['te'], som_lab.evaluate(X,som_lab.train_som(X,seed=42)[0],y,8,5)]
print("seed42 z TE %.4f purity %.4f | raw TE %.4f purity %.4f nodes %d"%(r42[0],r42[0]*0+som_lab.evaluate(Xz,som_lab.train_som(Xz,seed=42)[0],y,8,5)['purity'],r42[1]['te'],r42[1]['purity'],r42[1]['nodes_used']))
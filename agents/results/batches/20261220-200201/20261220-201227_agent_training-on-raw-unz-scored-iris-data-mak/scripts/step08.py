import som_lab, numpy as np
X, Xz, y = som_lab.load_iris(); names=np.unique(y)
def connected(nodes, cols=5):
    s=set(int(k) for k in nodes); seen=set(); stack=[next(iter(s))]
    while stack:
        k=stack.pop()
        if k in seen: continue
        seen.add(k); r,c=divmod(k,cols)
        for nk in (k-cols,k+cols,k-1 if c>0 else None,k+1 if c<cols-1 else None):
            if nk in s and nk not in seen: stack.append(nk)
    return len(seen)==len(s)
def sp_purity(bmu,yy):
    cnt={k:np.bincount(yy[bmu==k],minlength=3).argmax() for k in np.unique(bmu)}
    return float(np.mean([names[cnt[bmu[i]]]==yy[i] for i in range(len(yy))]))
def sp_per_species(bmu,yy):
    cnt={k:np.bincount(yy[bmu==k],minlength=3).argmax() for k in np.unique(bmu)}
    return {sp: float(np.mean([names[cnt[bmu[i]]]==yy[i] for i in range(len(yy)) if yy[i]==sp])) for sp in names}
Wz42,_=som_lab.train_som(Xz,seed=42); Wr42,_=som_lab.train_som(X,seed=42)
bz=som_lab.node_species(Xz,Wz42,y); br=som_lab.node_species(X,Wr42,y)
print("sanity: my purity z seed42 %.4f (lab %.4f); raw %.4f (lab %.4f)"%(
    sp_purity(bz,y), som_lab.evaluate(Xz,Wz42,y,8,5)['purity'],
    sp_purity(br,y), som_lab.evaluate(X,Wr42,y,8,5)['purity']))
rows=[]
for s in range(1,31):
    Wr,_=som_lab.train_som(X,seed=s); Wz,_=som_lab.train_som(Xz,seed=s)
    br=som_lab.node_species(X,Wr,y); bz=som_lab.node_species(Xz,Wz,y)
    er=som_lab.evaluate(X,Wr,y,8,5); ez=som_lab.evaluate(Xz,Wz,y,8,5)
    rows.append(dict(te_r=er['te'],te_z=ez['te'],pu_r=er['purity'],pu_z=ez['purity'],
        qe_r=er['qe'],qe_z=ez['qe'],nu_r=er['nodes_used'],nu_z=ez['nodes_used'],
        spp_r=sp_per_species(br,y),spp_z=sp_per_species(bz,y),
        vr=connected(np.unique(br[y=='versicolor'])),vz=connected(np.unique(bz[y=='versicolor']))))
g=lambda k: np.array([r[k] for r in rows])
dte=g('te_r')-g('te_z'); dpu=g('pu_r')-g('pu_z'); dq=g('qe_r')-g('qe_z')
print("TE: z %.4f raw %.4f | dTE %.4f sd %.4f | raw>z %d raw<z %d tie %d"%(g('te_z').mean(),g('te_r').mean(),dte.mean(),dte.std(ddof=1),(dte>0).sum(),(dte<0).sum(),(dte==0).sum()))
print("Purity: z %.4f raw %.4f | dP %.4f sd %.4f | raw lower %d higher %d tie %d"%(g('pu_z').mean(),g('pu_r').mean(),dpu.mean(),dpu.std(ddof=1),(dpu<0).sum(),(dpu>0).sum(),(dpu==0).sum()))
print("QE: z %.4f raw %.4f | dQE %.4f | nodes z %.1f raw %.1f"%(g('qe_z').mean(),g('qe_r').mean(),dq.mean(),g('nu_z').mean(),g('nu_r').mean()))
for sp in names: print("per-species purity %s: z %.4f raw %.4f"%(sp,np.mean([r['spp_z'][sp] for r in rows]),np.mean([r['spp_r'][sp] for r in rows])))
print("versicolor BMU nodes connected: z %d/30, raw %d/30"%(sum(r['vz'] for r in rows),sum(r['vr'] for r in rows)))
ez=som_lab.evaluate(Xz,Wz42,y,8,5); er=som_lab.evaluate(X,Wr42,y,8,5)
print("seed42 z: QE %.4f TE %.4f purity %.4f nodes %d | seed42 raw: QE %.4f TE %.4f purity %.4f nodes %d"%(
    ez['qe'],ez['te'],ez['purity'],ez['nodes_used'],er['qe'],er['te'],er['purity'],er['nodes_used']))
print("dTE seed42 = %.4f ; mean dTE seeds 1-20 = %.4f ; seeds 21-30 = %.4f"%(er['te']-ez['te'], dte[:20].mean(), dte[20:].mean()))
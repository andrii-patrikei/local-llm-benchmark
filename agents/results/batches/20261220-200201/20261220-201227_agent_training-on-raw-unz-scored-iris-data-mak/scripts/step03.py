import som_lab, numpy as np, statistics as st
X, Xz, y = som_lab.load_iris()
FN = som_lab.FEATURES if hasattr(som_lab,'FEATURES') else ['f0','f1','f2','f3']
print("features:", FN)
# feature dominance on raw map: spread of weights across nodes per feature, and per-feature
# separation of setosa BMUs vs the other two
seeds=list(range(1,31))
raw_spread=[]; z_spread=[]; setosa_driven=[]
for s in seeds:
    Wr,_=som_lab.train_som(X,seed=s); Wz,_=som_lab.train_som(Xz,seed=s)
    br=som_lab.node_species(X,Wr,y); bz=som_lab.node_species(Xz,Wz,y)
    for W,sp,acc in ((Wr,br,raw_spread),(Wz,bz,z_spread)):
        acc.append(W.std(axis=0))
    # which feature separates setosa nodes most (node-mean of feature, setosa BMUs vs others)
    nm=Wr.mean(axis=0)  # per-feature mean over nodes
    iset=np.array([y[b]=='setosa' for b in br]); ioth=~iset
    d=(nm[iset].mean(0)-nm[ioth].mean(0))  # per-feature gap between setosa-BMU and other-BMU node means
    setosa_driven.append(d/ (Wr.std(0).max()))
raw_spread=np.array(raw_spread); z_spread=np.array(z_spread)
print("raw weight-std across nodes, mean per feature:", np.round(raw_spread.mean(0),3),
      " argmax feature share:", np.round(np.bincount(raw_spread.argmax(1),minlength=4)/len(seeds),2))
print("z weight-std across nodes, mean per feature:", np.round(z_spread.mean(0),3))
sd=np.array(setosa_driven)
print("raw setosa-vs-others per-feature gap / max weight std, mean:", np.round(sd.mean(0),3),
      " argmax share:", np.round(np.bincount(sd.argmax(1),minlength=4)/len(seeds),2))
# 30-seed TE comparison
te_z=[];te_r=[];pu_z=[];pu_r=[]
for s in seeds:
    Wr,_=som_lab.train_som(X,seed=s); Wz,_=som_lab.train_som(Xz,seed=s)
    er=som_lab.evaluate(X,Wr,y,8,5); ez=som_lab.evaluate(Xz,Wz,y,8,5)
    te_r.append(er['te']); te_z.append(ez['te']); pu_r.append(er['purity']); pu_z.append(ez['purity'])
d=np.array(te_r)-np.array(te_z)
print("30 seeds: TE z %.4f raw %.4f | mean dTE %.4f sd %.4f | raw>z %d, raw<z %d, tie %d"%(
    st.mean(te_z),st.mean(te_r),d.mean(),d.std(ddof=1),(d>0).sum(),(d<0).sum(),(d==0).sum()))
dp=np.array(pu_r)-np.array(pu_z)
print("dPurity mean %.4f, raw lower in %d/30, raw higher in %d"%(dp.mean(),(dp<0).sum(),(dp>0).sum()))
import som_lab, numpy as np, statistics as st
X, Xz, y = som_lab.load_iris()
seeds=list(range(1,31))
raw_spread=[]; z_spread=[]; set_driven=[]; set_driven_z=[]
for s in seeds:
    Wr,_=som_lab.train_som(X,seed=s); Wz,_=som_lab.train_som(Xz,seed=s)
    br=som_lab.node_species(X,Wr,y); bz=som_lab.node_species(Xz,Wz,y)
    raw_spread.append(Wr.std(0)); z_spread.append(Wz.std(0))
    for W,sp,acc in ((Wr,br,set_driven),(Wz,bz,set_driven_z)):
        iset=np.array([y[b]=='setosa' for b in sp])
        gap=W[iset].mean(0)-W[~iset].mean(0)      # per feature gap between setosa-BMU and other-BMU nodes
        acc.append(gap/W.std(0))                  # normalised by across-node spread of that feature
raw_spread=np.array(raw_spread); z_spread=np.array(z_spread)
print("raw: mean across-node weight std per feature:", np.round(raw_spread.mean(0),3), " largest-feature share:", np.round(np.bincount(raw_spread.argmax(1),minlength=4)/30,2))
print("z  : mean across-node weight std per feature:", np.round(z_spread.mean(0),3))
for tag,acc in (("raw",set_driven),("z",set_driven_z)):
    a=np.array(acc); print(tag," setosa-vs-others gap/feature-spread mean:", np.round(a.mean(0),3), " argmax share:", np.round(np.bincount(a.argmax(1),minlength=4)/30,2))
te_z=[];te_r=[];pu_z=[];pu_r=[];qe_z=[];qe_r=[]
for s in seeds:
    Wr,_=som_lab.train_som(X,seed=s); Wz,_=som_lab.train_som(Xz,seed=s)
    er=som_lab.evaluate(X,Wr,y,8,5); ez=som_lab.evaluate(Xz,Wz,y,8,5)
    te_r.append(er['te']); te_z.append(ez['te']); pu_r.append(er['purity']); pu_z.append(ez['purity'])
    qe_r.append(er['qe']); qe_z.append(ez['qe'])
d=np.array(te_r)-np.array(te_z); dp=np.array(pu_r)-np.array(pu_z); dq=np.array(qe_r)-np.array(qe_z)
print("30 seeds TE: z %.4f raw %.4f | mean dTE %.4f sd %.4f | raw>z %d raw<z %d tie %d"%(
    st.mean(te_z),st.mean(te_r),d.mean(),d.std(ddof=1),(d>0).sum(),(d<0).sum(),(d==0).sum()))
print("dPurity mean %.4f sd %.4f | raw lower %d raw higher %d tie %d"%(dp.mean(),dp.std(ddof=1),(dp<0).sum(),(dp>0).sum(),(dp==0).sum()))
print("QE: z %.4f raw %.4f, mean dQE %.4f"%(st.mean(qe_z),st.mean(qe_r),dq.mean()))
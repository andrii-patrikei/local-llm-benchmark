import som_lab, numpy as np
X,Xz,y=som_lab.load_iris(); species=['setosa','versicolor','virginica']
idx={s:np.where(y==s)[0] for s in species}
cz={s:Xz[idx[s]].mean(0) for s in species}
def mm_of(W):
    b=som_lab.node_species(Xz,W,y); maj=np.empty(150,dtype='<U10')
    for k in np.unique(b):
        c,_=np.unique(y[b==k],return_counts=True); maj[b==k]=y[b==k][np.argmax(c)]
    return maj!=y
acc={s:np.zeros(4) for s in species}; cnt={s:np.zeros(2) for s in species}
perfeat={s:{'mis':np.zeros((0,4)),'cor':np.zeros((0,4))} for s in ['versicolor','virginica']}
for sd in range(20):
    W,_=som_lab.train_som(Xz,seed=sd); mis=mm_of(W)
    for s in ['versicolor','virginica']:
        m=idx[s]; mm=mis[m]
        perfeat[s]['mis']=np.vstack([perfeat[s]['mis'],Xz[m][mm]])
        perfeat[s]['cor']=np.vstack([perfeat[s]['cor'],Xz[m][~mm]])
for s in ['versicolor','virginica']:
    a=perfeat[s]['mis']; b=perfeat[s]['cor']
    print(f"{s}: n_mis={len(a)} n_cor={len(b)}")
    for j,f in enumerate(['f1_sepal_len','f2_sepal_wid','f3_petal_len','f4_petal_wid']):
        print(f"   {f}: mis {a[:,j].mean():+.3f} (sd {a[:,j].std(ddof=1):.3f}) | cor {b[:,j].mean():+.3f} (sd {b[:,j].std(ddof=1):.3f})")
    # squared contribution to 4-feature z distance
    contrib_a=((a-cz[s])**2).mean(0); contrib_b=((b-cz[s])**2).mean(0)
    print("   mean squared dev per feature (sum = 4-feature dist^2):")
    print("     mis", np.round(contrib_a,3), "sum", round(contrib_a.sum(),3))
    print("     cor", np.round(contrib_b,3), "sum", round(contrib_b.sum(),3))
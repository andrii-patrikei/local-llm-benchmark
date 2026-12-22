import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds=list(range(42,52))
inits=[("data",0.05),("normal",0.05),("normal",1.0),("normal",10.0),("uniform",1.0),("pca",0.05)]
summ={}
for init,sc in inits:
    nu=[];qe=[];te=[];pu=[]
    for s in seeds:
        W,_=som_lab.train_som(Xz, seed=s, init=init, init_scale=sc)
        e=som_lab.evaluate(Xz,W,y,8,5)
        nu.append(e['nodes_used']);qe.append(e['qe']);te.append(e['te']);pu.append(e['purity'])
    summ[init+str(sc)]=(nu,qe,te,pu)
    print("%-11s scale=%5.2f nodes_used=%s mean=%.2f sd=%.2f | QE=%.4f TE=%.4f purity=%.4f"%(
        init,sc,nu,np.mean(nu),np.std(nu,ddof=1),np.mean(qe),np.mean(te),np.mean(pu)))
base=summ["data0.05"]
for k,(nu,qe,te,pu) in summ.items():
    d=[a-b for a,b in zip(nu,base[0])]
    print(k,"vs data: nodes_used diffs",d,"mean=%.2f"%np.mean(d),"max|dQE|=%.2e"%max(abs(a-b) for a,b in zip(qe,base[1])))
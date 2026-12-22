import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
mu = Xz.mean(0); U,S,Vt = np.linalg.svd(Xz-mu, full_matrices=False)
P2 = Vt[:2]

def areas(W, rows=8, cols=5):
    proj = W @ P2.T; out=[]
    for r in range(rows-1):
        for c in range(cols-1):
            k0=r*cols+c; k1=k0+1; k2=k0+cols+1; k3=k0+cols
            a,b,cc,d = proj[k0],proj[k1],proj[k2],proj[k3]
            out.append(0.5*((a[0]*b[1]-b[0]*a[1])+(b[0]*cc[1]-cc[0]*b[1])+
                            (cc[0]*d[1]-d[0]*cc[1])+(d[0]*a[1]-a[0]*d[1])))
    return np.array(out)

summ={}
for sig,label in [((3.0,0.5),'slow'),((3.0,0.25),'fast')]:
    fl_sum=[]; fl_min=[]; fl_strict=[]; qe=[]; te=[]
    for s in range(20):
        W,_ = som_lab.train_som(Xz, sigma=sig, seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        qe.append(ev['qe']); te.append(ev['te'])
        a = areas(W)
        exp = 1 if a.sum()>0 else -1
        fl_sum.append(int((np.sign(a)!=exp).sum()))
        fl_min.append(min(int((a<0).sum()), int((a>0).sum())))
        fl_strict.append(int(((a*exp)<-0.05).sum()))  # non-degenerate flips
    summ[label]=(qe,te,fl_sum,fl_min,fl_strict)
    qe=np.array(qe); te=np.array(te)
    print(label,"QE mean",round(qe.mean(),4),"TE mean",round(te.mean(),4),
          "flip(sum) med/mean",np.median(fl_sum),round(np.mean(fl_sum),2),
          "flip(min) med",np.median(fl_min),"flip(strict>0.05) med/mean",np.median(fl_strict),round(np.mean(fl_strict),2),
          "maps with >=1 flip(sum)",int(np.sum(np.array(fl_sum)>=1)),"/20",
          "maps with >=1 strict",int(np.sum(np.array(fl_strict)>=1)),"/20")
# paired comparison per seed (flip sum)
fs=np.array(summ['slow'][2]); ff=np.array(summ['fast'][2])
print("paired diff fast-slow: mean",round((ff-fs).mean(),3),"wins fast",int((ff>fs).sum()),"ties",int((ff==fs).sum()),"wins slow",int((ff<fs).sum()))
print("median ratio fast/slow:", np.median(ff)/np.median(fs))
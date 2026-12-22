import som_lab, numpy as np, math
from itertools import combinations

X, Xz, y = som_lab.load_iris()
ROWS, COLS, N = 8, 5, 40

def comps(mask, conn4=True):
    idx=[int(k) for k in np.flatnonzero(mask)]
    if not idx: return 0
    cells={k:(k//COLS,k%COLS) for k in idx}; cs=set(cells.values()); seen=set(); nc=0
    nbrs=[(1,0),(-1,0),(0,1),(0,-1)] + ([(dr,dc) for dr in(-1,0,1) for dc in(-1,0,1)] if not conn4 else [])
    for k in idx:
        if k in seen: continue
        nc+=1; st=[k]; seen.add(k)
        while st:
            r,c=cells[st.pop()]
            for dr,dc in nbrs:
                w=(r+dr)*COLS+(c+dc)
                if (r+dr,c+dc) in cs and w not in seen: seen.add(w); st.append(w)
    return nc

rec=[]
for s in range(50):
    W,info=som_lab.train_som(Xz,seed=s); ev=som_lab.evaluate(Xz,W,y,ROWS,COLS)
    used=np.unique(som_lab.node_species(Xz,W,y)); m=np.ones(N,bool); m[used]=False
    rec.append((s,int(m.sum()),comps(m),comps(m,False)))
base={}
rng=np.random.default_rng(7)
for k in (3,4,5,6):
    cs=np.array([comps(np.isin(np.arange(N),c)) for c in combinations(range(N),k)]) if k in (3,4,5) \
       else np.array([comps(np.isin(np.arange(N),rng.integers(0,N,size=k))) for _ in range(400000)])
    base[k]=(float((cs<=2).mean()),float(cs.mean()))
    print("random k=%d: P(<=2 comps)=%.4f mean comps=%.3f (n=%d)"%(k,base[k][0],base[k][1],len(cs)))
ks=np.array([r[1] for r in rec]); obs=np.array([r[2] for r in rec]); obs8=np.array([r[3] for r in rec])
print("50 seeds: k histogram",dict(zip(*np.unique(ks,return_counts=True))))
print("comps(4n) histogram",dict(zip(*np.unique(obs,return_counts=True))))
print("<=2 comps: 4n %d/50 ; 8n %d/50 ; >=3 (4n) %d/50"%((obs<=2).sum(),(obs8<=2).sum(),(obs>=3).sum()))
exp_p=float(np.mean([base[k][0] for k in ks]))
print("expected P(<=2) under random placement, matched to observed k: %.4f"%exp_p)
def tail_ge(n,k,p): return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))
o20=17
print("first 20 seeds (0-19): <=2 comps = %d/20"%int((obs[:20]<=2).sum()))
print("binomial p for 17/20 with p=%.4f: %.3e ; for 44/50: %.3e"%(exp_p,tail_ge(20,17,exp_p),tail_ge(50,44,exp_p)))
print("under the hypothesis' claimed baseline p=0.275, P(>=17 of 20)=%.3e"%tail_ge(20,17,0.275))
print("seeds with >=3 comps (4n):",[rec[i][0] for i in range(50) if obs[i]>=3])
print("seeds with >=3 comps (8n):",[rec[i][0] for i in range(50) if obs8[i]>=3])
# seed 42 separately
W,_=som_lab.train_som(Xz,seed=42); u=np.unique(som_lab.node_species(Xz,W,y)); m=np.ones(N,bool); m[u]=False
print("seed 42: unused %d %s comps4=%d comps8=%d"%(m.sum(),np.flatnonzero(m).tolist(),comps(m),comps(m,False)))

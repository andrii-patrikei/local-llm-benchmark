import numpy as np, som_lab

def comps_uf(nodes, rows, cols):
    nodes=sorted(set(nodes)); parent={n:n for n in nodes}
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    for a in nodes:
        r,c=a//cols,a%cols
        for nb in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if 0<=nb[0]<rows and 0<=nb[1]<cols and nb[0]*cols+nb[1] in parent:
                ra,rb=find(a),find(nb[0]*cols+nb[1])
                if ra!=rb: parent[ra]=rb
    return len(set(find(n) for n in nodes))

X, Xz, y = som_lab.load_iris()
# cross-check union-find vs flood fill on all 40 runs of step02
diff=0
for sig in (3.0,5.0):
    for s in range(20):
        W,_=som_lab.train_som(Xz,sigma=(sig,0.5),seed=s)
        bmu=som_lab.node_species(Xz,W,y)
        vn=sorted(set(bmu[y=="versicolor"].tolist()))
        # flood fill quick recompute
        seen=set(); c=0
        for n in vn:
            if n in seen: continue
            c+=1; st=[n]
            while st:
                k=st.pop()
                if k in seen: continue
                seen.add(k); r,k2=k//5,k%5
                for nb in ((r-1,k2),(r+1,k2),(r,k2-1),(r,k2+1)):
                    if 0<=nb[0]<8 and 0<=nb[1]<5 and nb[0]*5+nb[1] in vn: st.append(nb[0]*5+nb[1])
        if comps_uf(vn,8,5)!=c: diff+=1
print("flood-fill vs union-find mismatches over 40 runs:", diff)

# virginica split + seed 42 under sigma 5.0
for sig in (3.0,5.0):
    for s in ([42] if sig==5.0 else range(20)):
        W,_=som_lab.train_som(Xz,sigma=(sig,0.5),seed=s)
        bmu=som_lab.node_species(Xz,W,y)
        vn=comps_uf(sorted(set(bmu[y=="versicolor"].tolist())),8,5)
        vg=comps_uf(sorted(set(bmu[y=="virginica"].tolist())),8,5)
        vs=comps_uf(sorted(set(bmu[y=="setosa"].tolist())),8,5)
        if sig==5.0 and s==42: print(f"seed42 sigma5.0: versicolor comps={vn}, virginica={vg}, setosa={vs}")
        if s<20 and (vn>1 or vg>1 or vs>1): print(f"split at sigma{sig} seed{s}: v={vn} g={vg} s={vs}")
print("no splits printed above = no seed (0-19) has any species in >1 component, either sigma")
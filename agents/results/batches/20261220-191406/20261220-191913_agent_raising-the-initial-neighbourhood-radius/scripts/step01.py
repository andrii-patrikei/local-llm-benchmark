import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in ev.items()})

# hand-made check of connectivity logic
def comps(nodes, rows, cols):
    nodes = set(nodes)
    seen=set(); c=0
    for n in nodes:
        if n in seen: continue
        c+=1; stack=[n]
        while stack:
            k=stack.pop()
            if k in seen: continue
            seen.add(k)
            r,k2=k//cols,k%cols
            for nb in ((r-1,k2),(r+1,k2),(r,k2-1),(r,k2+1)):
                if 0<=nb[0]<rows and 0<=nb[1]<cols:
                    kk=nb[0]*cols+nb[1]
                    if kk in nodes: stack.append(kk)
    return c
# 2x3 grid, nodes 0 and 2 (row0 cols0,2) not 4-adjacent; node 1 adjacent to both
print(comps([0,2],2,3), "expect 2")
print(comps([0,1,2],2,3), "expect 1")
print(comps([0,3],2,3), "expect 1")
print(comps([0,4,2],2,3), "expect 2")  # 0 adj 4? row0col0-row2col0 no (rows=2). 2 adj 4? row0col2,row1... node4=row1col0. 0-4 adjacent yes, 4-2? row1col0-row0col2 no. so comps: {0,4} and {2} -> 2

# versicolor nodes under baseline seed 42
bmu = som_lab.node_species(Xz, W, y)
vis_nodes = sorted(set(bmu[y=="versicolor"].tolist()))
print("seed42 versicolor nodes:", vis_nodes, "components:", comps(vis_nodes,8,5))
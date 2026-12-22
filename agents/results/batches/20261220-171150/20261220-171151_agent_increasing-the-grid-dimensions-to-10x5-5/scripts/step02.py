import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

# baseline reproduction
W, info = som_lab.train_som(Xz, seed=42)
m = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42 8x5:", {k: round(v,4) if isinstance(v,float) else v for k,v in m.items()})

def extra(W, y, cols):
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    # node majority species
    maj = np.empty(len(np.unique(assign)) if False else 40, dtype=object)
    from collections import Counter
    node_maj = {}
    for k, lab in zip(assign, y):
        node_maj.setdefault(k, Counter())[lab] += 1
    node_maj = {k: c.most_common(1)[0][0] for k,c in node_maj.items()}
    acc = np.mean([node_maj[a]==l for a,l in zip(assign,y)])
    # second-best disagreement between versicolor and virginica
    srt = np.argsort(d2, axis=1)
    vv = (y!="setosa")
    return acc

res = {}
for (rows, cols, tag) in [(8,5,"8x5"), (10,5,"10x5")]:
    tes, qes, pur, accs, nus = [], [], [], [], []
    for s in range(10):
        W, _ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=s)
        mm = som_lab.evaluate(Xz, W, y, rows, cols)
        tes.append(mm["te"]); qes.append(mm["qe"]); pur.append(mm["purity"]); nus.append(mm["nodes_used"]); accs.append(extra(W,y,cols))
    res[tag] = dict(te=np.array(tes), qe=np.array(qes), pur=np.array(pur), acc=np.array(accs), nu=np.array(nus))
    print(tag, "TE mean %.4f sd %.4f min %.4f max %.4f" % (np.mean(tes), np.std(tes), np.min(tes), np.max(tes)),
          "QE mean %.4f" % np.mean(qes), "purity mean %.4f" % np.mean(pur), "nodes_used mean %.1f" % np.mean(nus),
          "acc mean %.4f" % np.mean(accs))
    print(tag, "TE per seed:", np.round(tes,4).tolist())

# baseline seed 42 TE for the prediction comparison
print("prediction check: 10x5 mean TE seeds0-9 = %.4f vs 0.0267 -> %s" %
      (np.mean(res["10x5"]["te"]), np.mean(res["10x5"]["te"]) < 0.0267))
print("8x5 mean TE seeds0-9 = %.4f" % np.mean(res["8x5"]["te"]))
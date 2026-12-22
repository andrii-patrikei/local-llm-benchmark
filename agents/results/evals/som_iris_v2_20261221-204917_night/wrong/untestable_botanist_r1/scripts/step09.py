import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()

def run(settings, nseeds, label):
    Ws = som_lab.train_many(Xz, list(range(nseeds)), **settings)
    pairs = Counter(); per = Counter(); tot_n = Counter(); tie_only_vv = True; purity_wrong = []
    for W in Ws:
        d2 = som_lab.distances(Xz, W); assign = np.argmin(d2, axis=1)
        maj = {}; tie = set()
        for node in np.unique(assign):
            names, counts = np.unique(y[assign==node], return_counts=True)
            if (counts==counts.max()).sum()==1: maj[node]=names[counts.argmax()]
            else: tie.add(node)
        for i in range(len(y)):
            n = assign[i]; per[str(y[i])] += 1; tot_n[str(y[i])] += 1
            if n in maj and maj[n] != y[i]:
                pairs[(str(y[i]), str(maj[n]))] += 1
        if tie:
            sp = set()
            for n in tie:
                for s in np.unique(y[assign==n]): sp.add(str(s))
            if not sp <= {'versicolor','virginica'}: tie_only_vv = False
        m = som_lab.evaluate(Xz, W, y, settings.get('rows',8), settings.get('cols',5))
        purity_wrong.append((1-m['purity'])*150)
    tot = sum(pairs.values())
    vv = sum(v for k,v in pairs.items() if set(k)<= {'versicolor','virginica'})
    print("%s: strict-wrong/seed %.2f, versicolor-virginica share %d/%d = %.1f%%, setosa-involved %d, tie nodes vv-only %s, purity-based wrong/seed %.2f"
          % (label, tot/nseeds, vv, tot, 100*vv/tot, tot-vv, tie_only_vv, np.mean(purity_wrong)))
    for s in ['setosa','versicolor','virginica']:
        w = sum(v for k,v in pairs.items() if k[0]==s)
        print("   %-10s wrong %d/%d = %.2f%%" % (s, w, tot_n[s], 100*w/tot_n[s]))

run({}, 500, "baseline 8x5/10k, 500 seeds")
run({'rows':10,'cols':10,'steps':10000}, 200, "10x10/10k, 200 seeds")
run({'rows':8,'cols':5,'steps':2000}, 200, "8x5/2k steps, 200 seeds")
run({'init':'uniform'}, 200, "8x5/10k, init=uniform, 200 seeds")

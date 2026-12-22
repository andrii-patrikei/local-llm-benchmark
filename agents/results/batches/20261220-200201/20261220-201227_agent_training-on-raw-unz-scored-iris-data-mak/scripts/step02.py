import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(1,21))
res = {}
for data, tag in ((Xz,'z'), (X,'raw')):
    for s in seeds:
        W,_ = som_lab.train_som(data, seed=s)
        ev = som_lab.evaluate(data, W, y, 8, 5)
        res[(tag,s)] = (ev['qe'], ev['te'], ev['purity'], ev['nodes_used'])
import statistics as st
for tag in ('z','raw'):
    te=[res[(tag,s)][1] for s in seeds]; pu=[res[(tag,s)][2] for s in seeds]; qe=[res[(tag,s)][0] for s in seeds]
    print(tag, "TE mean %.4f min %.4f max %.4f | purity mean %.4f | QE mean %.4f | nodes mean %.1f"%(
        st.mean(te),min(te),max(te),st.mean(pu),st.mean(qe),st.mean([res[(tag,s)][3] for s in seeds])))
dte=[res[('raw',s)][1]-res[('z',s)][1] for s in seeds]
dpu=[res[('raw',s)][2]-res[('z',s)][2] for s in seeds]
dq=[res[('raw',s)][0]-res[('z',s)][0] for s in seeds]
print("per-seed dTE (raw-z):", np.round(dte,4))
print("mean dTE %.4f, sd %.4f, #raw>z: %d/20, #raw<z: %d, #equal: %d"%(st.mean(dte), st.stdev(dte), sum(d>0 for d in dte), sum(d<0 for d in dte), sum(d==0 for d in dte)))
print("mean dPurity %.4f, #lower: %d/20; mean dQE %.4f"%(st.mean(dpu), sum(d<0 for d in dpu), st.mean(dq)))
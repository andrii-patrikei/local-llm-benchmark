import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
step_counts = [500,1000,2000,4000,6000,8000,10000,15000,20000]
seeds = list(range(24))
R = {}
for sc in step_counts:
    qes = np.array([som_lab.train_som(Xz, steps=sc, seed=s)[1] and som_lab.evaluate(Xz, som_lab.train_som(Xz, steps=sc, seed=s)[0], y, 8, 5)['qe'] for s in seeds]) if False else None
    # train once per seed per step
    qes = []
    for s in seeds:
        W, info = som_lab.train_som(Xz, steps=sc, seed=s)
        qes.append(som_lab.evaluate(Xz, W, y, 8, 5)['qe'])
    qes = np.array(qes); R[sc] = (qes.max()-qes.min())/qes.mean()
    print(sc, "QE mean %.4f sd %.4f ratio %.4f" % (qes.mean(), qes.std(), R[sc]))
print("relative drop 2000->6000: %.1f%%" % (100*(R[2000]-R[6000])/R[2000]))
print("steepest drop:", max(((a,b,R[a]-R[b]) for a,b in zip(step_counts[:-1],step_counts[1:])), key=lambda t:t[2]))
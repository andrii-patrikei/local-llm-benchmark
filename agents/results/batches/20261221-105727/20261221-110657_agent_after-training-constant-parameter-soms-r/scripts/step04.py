import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
seeds = list(range(1, 21))
alphas = np.array([0.01, 0.02, 0.04, 0.08])

def run(cont_steps):
    disp = np.zeros((len(alphas), len(seeds), rows*cols))
    for i, s in enumerate(seeds):
        Wb, _ = som_lab.train_som(Xz, seed=s)
        for j, a in enumerate(alphas):
            Wc, _ = som_lab.train_som(Xz, steps=cont_steps, alpha=(a, a),
                                      sigma=(0.5, 0.5), seed=s, init=Wb)
            disp[j, i] = np.linalg.norm(Wc - Wb, axis=1)
    return disp

for cs in (1000, 2000):
    disp = run(cs)
    D1 = np.sqrt(np.mean(disp**2, axis=(1, 2)))          # RMS over nodes & seeds
    D2 = np.mean(np.sqrt(np.mean(disp**2, axis=2)), axis=1)  # mean of per-seed RMS
    s1 = np.polyfit(np.log(alphas), np.log(D1), 1)[0]
    s2 = np.polyfit(np.log(alphas), np.log(D2), 1)[0]
    print(f"cont={cs}: D1={np.round(D1,4)} slope1={s1:.3f} | D2 slope2={s2:.3f}")
    # per-seed slopes (D1 over seeds)
    slopes = [np.polyfit(np.log(alphas), np.log(np.sqrt(np.mean(disp[:, i]**2))), 1)[0]
              for i in range(len(seeds))]
    slopes = np.array(slopes)
    print(f"  per-seed slopes: mean {slopes.mean():.3f} min {slopes.min():.3f} max {slopes.max():.3f}; "
          f"n<0.6: {(slopes<0.6).sum()}/20, n in [0.6,1.4]: {((slopes>=0.6)&(slopes<=1.4)).sum()}/20")
    # successive ratios (doubling alpha)
    print("  D1 ratios for doubling:", np.round(D1[1:]/D1[:-1], 3))
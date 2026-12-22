import som_lab, numpy as np

# --- sanity test of reflections on a hand-made 2x3 map ---
rows, cols = 2, 3
k = np.arange(rows*cols); r, c = k//cols, k%cols
fr = (rows-1-r)*cols + c
fc = r*cols + (cols-1-c)
fb = (rows-1-r)*cols + (cols-1-c)
# node 0 (r0,c0) -> flip_rows: (1,0)=3 ; flip_cols: (0,2)=2 ; both: (1,2)=5
print("hand-check:", fr[0], fc[0], fb[0], "expect 3 2 5")
# apply to a weight array: W[k] = k
W = np.arange(6).reshape(6,1).astype(float)
print("flip_rows maps node0->node3:", W[fr][0], "expect 3")

# --- main computation, seeds 0-19, plus MAD reading ---
X, Xz, y = som_lab.load_iris()
def get_Ws(seeds):
    return {s: som_lab.train_som(Xz, seed=s)[0] for s in seeds}

def analyze(Ws):
    seeds = sorted(Ws)
    ids, rms, mad = [], [], []
    for a in range(len(seeds)):
        for b in range(a+1, len(seeds)):
            WA, WB = Ws[seeds[a]], Ws[seeds[b]]
            best_rms, best_mad = np.inf, np.inf
            for t in [np.arange(40), (7-k:=np.arange(40)//5*0+0) if False else None]:
                pass
            kk = np.arange(40); rr, cc = kk//5, kk%5
            Ts = [kk, (7-rr)*5+cc, rr*5+(4-cc), (7-rr)*5+(4-cc)]
            for t in Ts:
                d = WA - WB[t]
                best_rms = min(best_rms, np.sqrt(np.mean(d**2)))
                best_mad = min(best_mad, np.mean(np.abs(d)))
            rms.append(best_rms); mad.append(best_mad)
    return np.array(rms), np.array(mad)

rms1, mad1 = analyze(get_Ws(range(20)))
print(f"seeds 0-19: median rms {np.median(rms1):.4f}, frac<0.25 {np.mean(rms1<0.25):.3f}, frac<0.15 {np.mean(rms1<0.15):.3f}")
print(f"            median MAD {np.median(mad1):.4f}, frac MAD<0.15 {np.mean(mad1<0.15):.3f}")

# independent second set: seeds 100-119
rms2, mad2 = analyze(get_Ws(range(100,120)))
print(f"seeds 100-119: median rms {np.median(rms2):.4f}, frac<0.25 {np.mean(rms2<0.25):.3f}, median MAD {np.median(mad2):.4f}")
print(f"unified 40 seeds: median rms {np.median(np.concatenate([rms1,rms2])):.4f}, frac<0.25 {np.mean(np.concatenate([rms1,rms2])<0.25):.3f}, frac<0.15 {np.mean(np.concatenate([rms1,rms2])<0.15):.3f}")

# unaligned median on seeds 100-119 for completeness
Ws = get_Ws(range(100,120)); kk=np.arange(40)
un = [np.sqrt(np.mean((Ws[a]-Ws[b])**2)) for a in range(20) for b in range(a+1,20)]
print(f"seeds 100-119 unaligned median rms {np.median(un):.4f}")
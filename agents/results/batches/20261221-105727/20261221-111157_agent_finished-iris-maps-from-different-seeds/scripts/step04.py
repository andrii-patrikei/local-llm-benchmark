import som_lab, numpy as np

# --- sanity test of reflections on a hand-made 2x3 map ---
rows, cols = 2, 3
k = np.arange(rows*cols); r, c = k//cols, k%cols
fr = (rows-1-r)*cols + c
fc = r*cols + (cols-1-c)
fb = (rows-1-r)*cols + (cols-1-c)
print("hand-check node0 ->", fr[0], fc[0], fb[0], "expect 3 2 5")

X, Xz, y = som_lab.load_iris()
def get_Ws(seeds):
    return {s: som_lab.train_som(Xz, seed=s)[0] for s in seeds}

def analyze(Ws):
    seeds = sorted(Ws)
    kk = np.arange(40); rr, cc = kk//5, kk%5
    Ts = [kk, (7-rr)*5+cc, rr*5+(4-cc), (7-rr)*5+(4-cc)]
    rms, mad, un = [], [], []
    for a in range(len(seeds)):
        for b in range(a+1, len(seeds)):
            WA, WB = Ws[seeds[a]], Ws[seeds[b]]
            br, bm = np.inf, np.inf
            for t in Ts:
                d = WA - WB[t]
                br = min(br, np.sqrt(np.mean(d**2)))
                bm = min(bm, np.mean(np.abs(d)))
            rms.append(br); mad.append(bm)
            un.append(np.sqrt(np.mean((WA-WB)**2)))
    return np.array(rms), np.array(mad), np.array(un)

rms1, mad1, un1 = analyze(get_Ws(range(20)))
print(f"seeds 0-19:  median rms {np.median(rms1):.4f}  frac<0.25 {np.mean(rms1<0.25):.3f}  frac<0.15 {np.mean(rms1<0.15):.3f}")
print(f"             median MAD {np.median(mad1):.4f}  frac MAD<0.15 {np.mean(mad1<0.15):.3f}  frac MAD<0.25 {np.mean(mad1<0.25):.3f}")
print(f"             unaligned median {np.median(un1):.4f}")

rms2, mad2, un2 = analyze(get_Ws(range(100,120)))
print(f"seeds 100-119: median rms {np.median(rms2):.4f}  frac<0.25 {np.mean(rms2<0.25):.3f}  median MAD {np.median(mad2):.4f}  unaligned median {np.median(un2):.4f}")

allr = np.concatenate([rms1, rms2]); allm = np.concatenate([mad1, mad2]); allu = np.concatenate([un1, un2])
print(f"40 seeds pooled: median rms {np.median(allr):.4f}  frac<0.25 {np.mean(allr<0.25):.3f}  frac<0.15 {np.mean(allr<0.15):.3f}  median MAD {np.median(allm):.4f}")
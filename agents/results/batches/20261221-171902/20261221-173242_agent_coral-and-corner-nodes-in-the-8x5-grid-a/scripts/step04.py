import som_lab, numpy as np
from math import comb

X, Xz, y = som_lab.load_iris()
r = np.arange(8)[:, None]; c = np.arange(5)[None, :]
EM = ((r == 0) | (r == 7) | (c == 0) | (c == 4)).ravel()
CORNER = ((r == 0) | (r == 7)) & ((c == 0) | (c == 4))
CORNER = CORNER.ravel()
print("corner nodes:", int(CORNER.sum()), "/40")

def binom_le(n, x, p=22/40):
    return sum(comb(n, i) * p**i * (1-p)**(n-i) for i in range(x+1))

all_shares = []
tot_k = 0; tot_edge = 0; tot_corner = 0
below = 0; above = 0; gt35 = 0; ge55 = 0
for s in list(range(20)) + list(range(100, 120)) + list(range(200, 220)):
    W, _ = som_lab.train_som(Xz, seed=s)
    assign = som_lab.node_species(Xz, W, y)
    empty = np.setdiff1d(np.arange(40), np.unique(assign))
    k = len(empty); e = int(EM[empty].sum()); cc = int(CORNER[empty].sum())
    tot_k += k; tot_edge += e; tot_corner += cc
    sh = e / k
    all_shares.append(sh)
    below += sh < 0.55; above += sh > 0.55
    gt35 += sh > 0.35; ge55 += sh >= 0.55

all_shares = np.array(all_shares)
print(f"60 seeds (0-19,100-119,200-219): k total {tot_k}, edge-empty total {tot_edge}, corner-empty {tot_corner}")
print(f"mean edge share {all_shares.mean():.3f}, median {np.median(all_shares):.3f}, min {all_shares.min():.2f}, max {all_shares.max():.2f}")
print(f"seeds below chance 0.55: {below}/60, above: {above}/60; share>0.35: {gt35}/60; share>=0.55: {ge55}/60")
print(f"pooled binomial P(edge-empty <= {tot_edge} | k={tot_k}, p=0.55) = {binom_le(tot_k, tot_edge):.2e}")
print(f"corner share of empty: {tot_corner}/{tot_k} = {tot_corner/tot_k:.3f} vs chance 4/40 = 0.10")
# interior share for contrast
INT = ~EM
print(f"interior share of empty: {tot_k-tot_edge}/{tot_k} = {(tot_k-tot_edge)/tot_k:.3f} vs chance 18/40 = 0.45")
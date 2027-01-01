import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, PowerNorm


def done(f, name):
    f.savefig(name + ".png", dpi=100)


#### centres
c = np.genfromtxt("centres.csv", delimiter=",", skip_header=1)
x, y = np.linspace(-2.1, .7, 700), np.linspace(-1.25, 1.25, 625)
C = x + 1j * y[:, None]
z, m = 0 * C, np.ones(C.shape, bool)
for _ in range(80):
    z[m] = z[m] ** 2 + C[m]
    m &= abs(z) < 4
f, a = plt.subplots(figsize=(11, 10))
a.imshow(m, extent=[-2.1, .7, -1.25, 1.25], origin="lower", cmap="Greys", vmax=4)
a.plot(c[:, 0], c[:, 1], ".", ms=1.5)
a.set(title="Centres", xlabel="real", ylabel="imaginary")
done(f, "centres")
#### orbits
p, x, y = np.genfromtxt("orbits.csv", delimiter=",", skip_header=1).T
f, a = plt.subplots(figsize=(11, 8))
T = [(.1, .1)]
for _ in range(20000):
    T.append((1 - 1.4 * T[-1][0] ** 2 + T[-1][1], .3 * T[-1][0]))
a.plot(*np.array(T[100:]).T, ",", c="grey")
k = np.argsort(-p)
s = a.scatter(x[k], y[k], c=p[k], s=9)
f.colorbar(s, label="period")
a.set(title="Orbits", xlabel="x", ylabel="y")
done(f, "orbits")
#### discs
d = np.genfromtxt("discs.csv", delimiter=",", skip_header=1)
g = np.zeros((1000, 1000))
u = np.arange(1000) + .5
for x, y, r in d:
    i, j = np.flatnonzero(abs(u - y) <= r), np.flatnonzero(abs(u - x) <= r)
    g[np.ix_(i, j)] += (u[j] - x) ** 2 + (u[i][:, None] - y) ** 2 <= r * r
f, a = plt.subplots(figsize=(11, 10))
q = a.pcolormesh(np.arange(1001), np.arange(1001), g)
a.set_aspect("equal")
f.colorbar(q, label="discs")
a.set(title="Discs", xlabel="x", ylabel="y")
done(f, "discs")
#### recurrence
s = np.genfromtxt("signal.csv", delimiter=",", skip_header=1)[:, 1]
i = np.arange(1000)
D = np.max([abs(s[i + t][:, None] - s[i + t]) for t in (0, 7, 14)], axis=0)
f, a = plt.subplots(figsize=(11, 10))
q = a.imshow(np.minimum(D, 40) ** .5, cmap="Blues_r", origin="lower", extent=[1999.5, 2999.5, 1999.5, 2999.5])
f.colorbar(q, label="root of the distance")
a.set(title="Recurrence", xlabel="i", ylabel="j")
done(f, "recurrence")
#### energies
S, E = np.load("states.npy"), np.genfromtxt("energies.csv", delimiter=",", skip_header=1)[:, 1]
f, A = plt.subplots(2, 3, figsize=(11, 8))
for a, d, e in zip(A.flat, S, E):
    a.imshow(d, norm=PowerNorm(.5), origin="lower", extent=[-8.04, 8.04, -8.04, 8.04])
    a.set_title(f"E = {e:.2f}")
f.suptitle("States")
f.supxlabel("x")
f.supylabel("y")
done(f, "energies")
#### ship
S = np.load("ship.npy").astype(float)
S[S == 0] = np.nan
f, a = plt.subplots(figsize=(11, 8))
cm0 = plt.get_cmap("viridis")
cm = plt.get_cmap("viridis").with_extremes(bad="red")
h = 1 / 1800
q = a.imshow(S, norm=LogNorm(400, 5000), cmap=cm, origin="lower", extent=[-1 - h, 1 - h, -2 / 3 - h, 2 / 3 - h])
f.colorbar(q, label="steps")
a.set(title="Ship", xlabel="x (1e-31)", ylabel="y (1e-31)")
done(f, "ship")

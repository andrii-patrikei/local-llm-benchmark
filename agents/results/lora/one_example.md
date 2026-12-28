# One training example (cells_045)

The small model learns to write the parts marked **learn**. The rest it only reads.

**Claim:** Holding sigma constant at 1.0 (no decay) lowers the mean QE and lowers the mean topographic error.

**True answer:** PARTLY_SUPPORTED. mean QE +0.2154 (standard error 0.0005, 1000 seeds): fails; mean topographic error -0.0382 (standard error 0.0004, 1000 seeds): holds

## Learn: a script

> Plan: read lab module, baseline check, test sigma constant 1.0 vs default sigma (4.0,0.5). Need interpret: holding sigma constant at 1.0 means sigma=(1.0,1.0). Compare mean QE and TE over many seeds same seeds. At least 200 seeds.
>
> Also check other metrics? QE/TE.
>
> First reproduce baseline.

Testing constant σ=1.0 vs decaying σ — first reproducing the baseline, then comparing on matched seeds.

~~~python
import inspect, cells_lab
print(inspect.getsource(cells_lab.train_som)[:2000])
print(inspect.getsource(cells_lab.evaluate)[:1500])
X,Xz,y=cells_lab.load_cells()
print(X.shape, Xz.shape, len(y))
W,info=cells_lab.train_som(Xz, seed=11)
print(cells_lab.evaluate(Xz,W,y,9,6))
~~~

**purpose:** Baseline check and inspect lab API

## Read: the output

~~~
script: scripts/step01.py
exit code: 0   time: 0.14 s
--- stdout ---
def train_som(X, **settings):
    """One map. settings: rows, cols, steps, alpha, sigma, seed, init, init_scale, record_every."""
    return som_lab.train_som(X, **{**DEFAULTS, **settings})

def evaluate(Xz, W, y, rows, cols):
    """All four benchmark metrics in one dict."""
    d2 = distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    return {
        "qe": quantisation_error(d2),
        "te": topographic_error(d2, cols),
        "nodes_used": int(len(np.unique(assign))),
        "nodes_total": int(rows * cols),
        "purity": purity(d2, y),
    }

(569, 30) (569, 30) 569
{'qe': 2.6338104823752766, 'te': 0.0632688927943761, 'nodes_used': 54, 'nodes_total': 54, 'purity': 0.9525483304042179}
~~~

## Learn: a script

> Baseline matches: QE 2.6338 TE 0.0633.
>
> Now test 200 seeds? Use 200 seeds paired. Compute mean diff, SE, count lower.
>
> Sigma constant: sigma=(1.0,1.0) vs default (4.0,0.5). Keep alpha default, steps etc.
>
> Use train_many / evaluate_many.

~~~python
import numpy as np, cells_lab
X,Xz,y=cells_lab.load_cells()
seeds=list(range(200))
Ws_base=cells_lab.train_many(Xz, seeds)  # defaults
ev_base=cells_lab.evaluate_many(Xz, Ws_base, y, 9, 6)
Ws_const=cells_lab.train_many(Xz, seeds, sigma=(1.0,1.0))
ev_const=cells_lab.evaluate_many(Xz, Ws_const, y, 9, 6)
for k in ['qe','te','nodes_used','purity']:
    print(k, 'base mean', float(np.mean(ev_base[k])), 'const mean', float(np.mean(ev_const[k])))
dq=ev_const['qe']-ev_base['qe']; dt=ev_const['te']-ev_base['te']
print('QE diff mean', float(np.mean(dq)), 'SE', float(np.std(dq,ddof=1)/np.sqrt(len(dq))), 'n const lower', int(np.sum(dq<0)), '/200')
print('TE diff mean', float(np.mean(dt)), 'SE', float(np.std(dt,ddof=1)/np.sqrt(len(dt))), 'n const lower', int(np.sum(dt<0)), '/200')
print('purity diff mean', float(np.mean(ev_const['purity']-ev_base['purity'])))
print('nodes_used base mean', float(np.mean(ev_base['nodes_used'])), 'const', float(np.mean(ev_const['nodes_used'])))
~~~

**purpose:** Paired 200-seed comparison constant sigma 1.0 vs default

## Read: the output

~~~
script: scripts/step02.py
exit code: 0   time: 1.08 s
--- stdout ---
qe base mean 2.6294753706007215 const mean 2.844211996076156
te base mean 0.05695957820738137 const mean 0.019217926186291742
nodes_used base mean 54.0 const mean 53.99
purity base mean 0.9558875219683657 const mean 0.9562302284710017
QE diff mean 0.21473662547543435 SE 0.0009698553501574119 n const lower 0 /200
TE diff mean -0.03774165202108963 SE 0.0008973431731419116 n const lower 200 /200
purity diff mean 0.0003427065026361992
nodes_used base mean 54.0 const 53.99
~~~

## Learn: the verdict

> Interesting: TE lowers strongly, QE higher (worse). So hypothesis: lowers mean QE AND lowers TE. First fails, second holds => PARTLY_SUPPORTED.
>
> Need double-check reading: holding sigma constant at 1.0 (no decay) - yes sigma=(1,1). Could alternative interpretation? Possibly sigma constant throughout but value 1.0. That's it.
>
> Check robustness? Maybe also  ... Might want larger seeds to confirm? Already 200, diff huge SE tiny, 0/200 QE lower, 200/200 TE lower. Very conclusive.
>
> Check also maybe they meant compared to seed 11 baseline? Task notes warn: If hypothesis compares two settings but prediction compares one... judge hypothesis compare two settings on same seeds. We did.
>
> Need submit PARTLY_SUPPORTED, parts: QE lower - no, TE lower - yes.
>
> Evidence numbers must appear. Provide numbers dict.

**verdict:** PARTLY_SUPPORTED

**parts:** [{"part": "Holding sigma constant at 1.0 lowers mean QE", "holds": "no", "evidence": "200 paired seeds: default mean QE 2.6295 vs constant-sigma mean QE 2.8442; diff +0.2147 (SE 0.0010), constant lower in 0/200 seeds."}, {"part": "Holding sigma constant at 1.0 lowers mean topographic error", "holds": "yes", "evidence": "200 paired seeds: default mean TE 0.0570 vs constant-sigma mean TE 0.0192; diff -0.0377 (SE 0.0009), constant lower in 200/200 seeds."}]

**evidence:** Baseline seed 11 reproduced (QE 2.6338, TE 0.0633). On 200 matched seeds, sigma=(1.0,1.0) raised mean QE from 2.6295 to 2.8442 (0/200 lower) but lowered mean TE from 0.0570 to 0.0192 (200/200 lower).

**reading:** Constant sigma interpreted as sigma=(1.0, 1.0) with all other defaults (9x6, 12000 steps, alpha 0.5->0.02, init=data) held fixed; compared mean QE and TE between default sigma=(4.0,0.5) and constant sigma on the same 200 seeds.

**not_tested:** Other constant sigma values, other grids/steps/alpha, and purity/nodes_used effects beyond reporting they were essentially unchanged.

**numbers:** {"qe_default_mean": 2.6294753706007215, "qe_const_mean": 2.844211996076156, "qe_diff_mean": 0.214736625475434, "qe_diff_se": 0.000969855350157, "qe_const_lower_count": 0, "te_default_mean": 0.056959578207381, "te_const_mean": 0.019217926186292, "te_diff_mean": -0.03774165202109, "te_diff_se": 0.000897343173142, "te_const_lower_count": 200, "n_seeds": 200}

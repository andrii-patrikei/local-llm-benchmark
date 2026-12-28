import subprocess, os
os.environ['SOM_THREADS']='1'
code = '''
import movement_lab as ml, numpy as np
means5, means12 = {}, {}
for seed in range(10):
    means5[seed] = ml.score(ml.robust_links, seeds=(seed,), sets=ml.SETS)["mean"]
    means12[seed] = ml.score(ml.robust_links, seeds=(seed, size=12, passes=150), sets=ml.SETS)["mean"]
d=np.array([means12[s]-means5[s] for s in range(10)])
print("diffs", d)
print("counts", np.sum(d>0), np.sum(d==0), np.sum(d<0))
print("mean", round(np.mean(d),5), "se", round(np.std(d,ddof=1)/np.sqrt(10),5), "std", round(np.std(d,ddof=1),5))
'''
f=open('/tmp/comp.py','w'); f.write(code); f.close()
r=subprocess.run(['python', '/tmp/comp.py'], capture_output=True, text=True)
print(r.stdout)
print(r.stderr)

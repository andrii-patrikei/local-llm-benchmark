import numpy as np, json
res = json.load(open('tmp/scan.json'))
for k in ["0.25,0.5", "1.0,1.0", "0.1,0.5", "0.4,1.0"]:
    m = np.array(res[k]['msd2'])
    print(k, "r=%.2f"%res[k]['r'], "MSD2 per seed:", np.round(m,4), "mean=%.4f sd=%.4f"%(m.mean(), m.std()))
print("ratio of means (1.0,1.0)/(0.25,0.5) =", res["1.0,1.0"]['msd2'] and np.mean(res["1.0,1.0"]['msd2'])/np.mean(res["0.25,0.5"]['msd2']))
print("ratio of means (0.4,1.0)/(0.1,0.5) =", np.mean(res["0.4,1.0"]['msd2'])/np.mean(res["0.1,0.5"]['msd2']))
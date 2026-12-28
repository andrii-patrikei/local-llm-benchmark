import numpy as np
d = {0:0.06851851851851831,1:0.05046296296296293,2:0.040277777777777635,3:0.04305555555625,4:0.08101851851851849,5:0.08796296296296313,6:0.08472222222222237,7:0.08240740740740737,8:0.05509259259259258,9:0.07777777777777783}
arr = np.array(list(d.values()))
print("mean diff", np.mean(arr), "sd diff", np.std(arr, ddof=1), "frac >=3", np.mean(arr>=3), "count >=3", np.sum(arr>=3), "frac >=0", np.mean(arr>=0))
print("max diff", np.max(arr), "min diff", np.min(arr))

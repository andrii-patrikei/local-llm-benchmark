import numpy as np
qe_std, te_std = 0.0043, 0.0150   # 20 seeds
qe_mean, te_mean = 0.3721, 0.0157
print("QE: mean=%.4f std=%.4f CV=%.1f%%" % (qe_mean, qe_std, 100*qe_std/qe_mean))
print("TE: mean=%.4f std=%.4f CV=%.1f%%" % (te_mean, te_std, 100*te_std/te_mean))
print("std TE / std QE ratio = %.1f" % (te_std/qe_std))
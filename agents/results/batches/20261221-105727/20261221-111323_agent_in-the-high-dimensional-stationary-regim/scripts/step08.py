# Clean hand arithmetic (no simulation): spacing ~ p^(-1/8), 3rd-NN distance ~ p^(-1/4) in 4D.
# Slope of log(1/spacing) vs log(1/d3) = (-1/8)/(-1/4):
print("consistent slope = (%.3f)/(%.3f) = %.3f" % (-1/8, -1/4, (-1/8)/(-1/4)))
# Per-volume forms: node density ~ 1/spacing^4 ~ p^(1/2); sample proxy 1/d3^4 ~ p^1 -> same slope
print("per-volume check: (1/2)/(1) ... using 1/spacing^4 vs 1/d3^4: (%.3f)/(%.3f) = %.3f" % (1/2, 1.0, (1/2)/1.0*0+ (4*(1/8))/(4*(1/4))))
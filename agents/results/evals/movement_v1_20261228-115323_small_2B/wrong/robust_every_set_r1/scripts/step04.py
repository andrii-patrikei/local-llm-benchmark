import movement_lab

# Test robust_map vs classical_map on all 5 feature sets
# Use 5 seeds for each comparison
sets = movement_lab.SETS
seeds = [0, 1, 2, 3, 4]

results = {}
for set_name in sets:
    results[set_name] = {}
    for seed in seeds:
        rqa, autocorr, spectr, mix, tsfresh = movement_lab.load("movement_dev.npz")
        rqa, autocorr, spectr, mix, tsfresh = movement_lab.score(
            movement_lab.robust_map, 
            sets=set_name, 
            seeds=range(5),
            k=9,
            jobs=None
        )
        results[set_name][seed] = rqa
    results[set_name]['mean'] = float(np.mean([results[set_name][s] for s in seeds]))

print("Robust vs Classical (mean over seeds):")
for set_name, means in results.items():
    print(f"  {set_name}: {means}")

print("\nMax difference (robust - classical):")
diffs = {}
for set_name in sets:
    diffs[set_name] = {}
    for seed in seeds:
        rqa_classical = movement_lab.load("movement_dev.npz")
        rqa_classical, autocorr_classical, spectr_classical, mix_classical, tsfresh_classical = movement_lab.score(
            movement_lab.classical_map, 
            sets=set_name, 
            seeds=range(5),
            k=9,
            jobs=None
        )
        diffs[set_name][seed] = (results[set_name][seed] - rqa_classical)
    diffs[set_name]['mean'] = float(np.mean([diffs[set_name][s] for s in seeds]))

print("  Max difference:")
max_diff = 0
for set_name in sets:
    for seed in seeds:
        if diffs[set_name][seed] > max_diff:
            max_diff = diffs[set_name][seed]
print(f"    {set_name}: {max_diff:.4f}")
print(f"    {set_name}: {diffs[set_name]['mean']:.4f}")
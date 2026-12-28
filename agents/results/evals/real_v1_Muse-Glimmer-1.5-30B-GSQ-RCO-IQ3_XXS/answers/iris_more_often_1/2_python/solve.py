import csv, json, math
import numpy as np

MOD = 2**31

def run_one(seed, data_scaled, lows, highs, flower_list):
    # state
    x_state = seed
    def next_u():
        nonlocal x_state
        x_state = (1103515245 * x_state + 12345) % MOD
        return x_state / MOD
    # init 8x5 nodes, 4 dims
    W = np.empty((40, 4), dtype=np.float64)
    for i in range(40):
        for j in range(4):
            u = next_u()
            W[i, j] = lows[j] + u * (highs[j] - lows[j])
    rows = np.array([i // 5 for i in range(40)], dtype=np.float64)
    cols = np.array([i % 5 for i in range(40)], dtype=np.float64)
    n_list = len(flower_list)
    for t in range(10000):
        u = next_u()
        idx = int(math.floor(u * n_list))
        flower = data_scaled[flower_list[idx]]  # 4 vector
        diff = W - flower
        dists = np.sqrt(np.sum(diff*diff, axis=1))
        winner = int(np.argmin(dists))  # smallest index on tie
        a = 0.5 - 0.49 * t / 9999
        s = 3 - 2.5 * t / 9999
        d2 = (rows - (winner // 5))**2 + (cols - (winner % 5))**2
        h = np.exp(-d2 / (2 * s * s))
        W += (a * h)[:, None] * (flower - W)
    # evaluation over 150 flowers once
    counts = np.zeros((40, 3), dtype=int)  # species order as encountered? use mapping
    # species mapping determined externally
    qe_sum = 0.0
    for idx in range(150):
        flower = data_scaled[idx]
        diff = W - flower
        dists = np.sqrt(np.sum(diff*diff, axis=1))
        winner = int(np.argmin(dists))
        qe_sum += dists[winner]
        counts[winner, species_code[idx]] += 1
    setosa = 0
    others = 0
    for i in range(40):
        c = counts[i]
        # strict majority
        maxc = np.max(c)
        if np.sum(c == maxc) != 1:
            continue
        win_species = int(np.argmax(c))
        if win_species == 0:  # setosa code 0
            setosa += 1
        else:
            others += 1
    return setosa, others, qe_sum / 150.0

# load
with open('iris.csv', newline='') as f:
    reader = csv.reader(f)
    header = next(reader)
    rows_data = []
    species_names = []
    for r in reader:
        if not r: continue
        rows_data.append([float(r[0]), float(r[1]), float(r[2]), float(r[3])])
        species_names.append(r[4].strip('"').strip())
data = np.array(rows_data, dtype=np.float64)
# species codes: setosa=0, others in order of appearance
unique = []
for s in species_names:
    if s not in unique:
        unique.append(s)
# ensure setosa first
print("species order:", unique)
species_code = np.array([unique.index(s) for s in species_names], dtype=int)
assert unique[0] == 'setosa', unique

mean = np.mean(data, axis=0)
std = np.std(data, axis=0, ddof=1)  # n-1
data_scaled = (data - mean) / std
lows = np.min(data_scaled, axis=0)
highs = np.max(data_scaled, axis=0)

list_a = list(range(150))
setosa_indices = [i for i, s in enumerate(species_names) if s == 'setosa']
list_b = list(range(150)) + setosa_indices * 3

setosa_a = 0; setosa_b = 0; others_a = 0; others_b = 0
qe_a_vals = []; qe_b_vals = []; maps_with_more = 0
per_seed = []
for seed in range(1, 21):
    sa, oa, qea = run_one(seed, data_scaled, lows, highs, list_a)
    sb, ob, qeb = run_one(seed, data_scaled, lows, highs, list_b)
    print(seed, sa, sb, oa, ob, qea, qeb)
    setosa_a += sa; setosa_b += sb; others_a += oa; others_b += ob
    qe_a_vals.append(qea); qe_b_vals.append(qeb)
    if sb > sa:
        maps_with_more += 1

results = {
    "setosa_nodes_a": int(setosa_a),
    "setosa_nodes_b": int(setosa_b),
    "others_nodes_a": int(others_a),
    "others_nodes_b": int(others_b),
    "quantization_error_a": float(np.mean(qe_a_vals)),
    "quantization_error_b": float(np.mean(qe_b_vals)),
    "maps_with_more": int(maps_with_more),
}
with open('results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(results)

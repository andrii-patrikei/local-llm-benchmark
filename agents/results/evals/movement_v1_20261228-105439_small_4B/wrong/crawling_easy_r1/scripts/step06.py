import movement_lab
import numpy as np

# Load spectr data
X, y, child = movement_lab.load("spectr")
crawling_mask = (y == 2)
print(f"Crawling segments: {crawling_mask.sum()} / {len(y)}")

# Test with multiple seeds
seeds = range(5)
crawling_rates = []

for seed in seeds:
    k = 9
    folds = movement_lab.folds(child, seed, k)
    
    crawling_corrects = []
    
    for i in range(len(folds)):
        te = folds[i]
        tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
        
        # Run robust_map
        groups_tr, groups_te = movement_lab.robust_map(X[tr], X[te], seed)
        
        # Name the groups
        group_names = movement_lab.name_groups(groups_tr, y[tr])
        task_names = group_names[groups_te]
        
        # Count crawling correctly classified
        crawling_test = (y[te] == 2)
        crawling_correct = (task_names[crawling_test] == 2)
        crawling_rates.append(crawling_correct.mean())
        print(f"Seed {seed}, fold {i}: {crawling_correct.mean()*100:.1f}%")
    
    crawling_rates.append(np.mean(crawling_rates))
    print(f"Seed {seed} (mean over folds): {np.mean(crawling_rates)*100:.1f}%")

print(f"\nOverall mean crawling rate: {np.mean(crawling_rates)*100:.1f}%")
print(f"Std: {np.std(crawling_rates)*100:.1f}%")
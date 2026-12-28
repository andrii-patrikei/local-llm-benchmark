import movement_lab

# Test the hypothesis: rqa should perform worse than 0.5
# Compare rqa against other methods on the same seeds (use integers)

seeds = [1, 2, 3, 4, 5]

print("Testing rqa vs other methods...")
for s in ["rqa", "autocorr", "spectr", "mix", "tsfresh"]:
    rqa_result = movement_lab.score(movement_lab.robust_map, seeds=s, k=9)
    print(f"{s}: {rqa_result['mean']:.4f}")

# The hypothesis says rqa gets < 0.5
print(f"\nRQA mean: {rqa_result['mean']:.4f}")
print(f"RQA passes hypothesis (<0.5): {rqa_result['mean'] < 0.5}")
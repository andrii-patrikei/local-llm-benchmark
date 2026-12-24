# Call 9 as lit_narrators, 1619 tokens

## Thinking

View 3-5 sentences. Ideas exactly 2 different principles, different parts.

Need avoid tried ideas. Principles from field: narrator consistency, shared core, side characters, order, editor cuts repeats.

Need concrete changes for vote_links current best.

Ideas:

1. part: voting / training? Use consistency across maps as trust weight: maps that agree? Or weight each map's vote by how stable its assignment is? Principle: Trust a witness because he is consistent, not loud.

Change: In vote_links, compute per map a consistency score: fraction of rows whose winner node is stable under small jitter? Or agreement between map's partition (node assignment) and ... Simpler: compute for each map, second iteration? Could do duplicate map with different seed? Hmm.

Alternative: Weight maps by their link entropy / sharpness? Loud maps have many links diag?

Better: For each map, compute leave-one? Might be heavy.

Simpler concrete: Run each map twice? No.

Idea 1: part voting. Weight each map's Q contribution by inverse of winner margin ambiguity: maps where many rows have close best/second get downweighted globally? But gate links tried per link.

Use consensus filtering: after accumulating S, keep only pairs with high cross-map agreement count? Count number of maps where a pair co-assigned, threshold? That is editor cuts repeats? Actually keep what changes meaning.

Second idea: side characters explain main ones: Use second-best node as context was tried (runner-up). Side characters maybe use features? Or use low-frequency ???

Order of telling changes belief: order of training passes? Schedule? SOM training order random pick already. Change passes order: train maps sequentially with curriculum? Or test placement order?

Another principle: What all versions share is probably true. Intersection of maps: only keep links present in > half maps.

But tried consensus among spectral starts no gain, overcluster merge failed.

Need distinct parts: one training, one groups/placing.

Idea A (training): Sequentially train maps, initialize next map from previous map's prototypes perturbed, so maps are not independent witnesses but chain? Order principle: telling order changes belief. Could do curriculum: first maps with larger radius, later... Diverse schedules tried and failed.

Idea B (placing): Assign test rows by order of ... Use training rows majority but weighted by map consistency? Tried nearest training rows failed small.

Maybe use side characters: features that are rarely discriminative? In rqa, crawling split into two: maybe crawling duplicates create two subclusters because two recordings per child - within-child normalization creates duplicate distribution? Wait crawling recorded twice, so two segments per child from same task but maybe systematically different? If we use features ???

Side characters explain main ones: Use second-order structure: rows that are runner-up to multiple nodes are bridges; use them to define ???

Think of concrete novel: In vote_links, currently S uses only winner node pair Q[a,a]. Links C includes best-second pairs. Side characters = second-best nodes: Use them as "context" to sharpen: For each row, define its context vector as Q[a] + 0.5*Q[b] ??? Tried runner-up as context gave 0.0000 - similar variation, avoid.

Trust consistent witness: Weight each map by stability measured by retraining same seed with passes 200 vs 400? Compute agreement of winner assignments between passes 200 and 400 version; weight map by agreement. That's new: consistency across time/order, not loudness (link counts). Part: training or voting.

Second idea: Editor cuts what repeats: In features, remove duplicate/redundant features? rqa 27 features many correlated. Compute correlation on training, drop one of each pair with |corr|>0.9, keep rest. That cuts repeats, keeps what changes meaning. Part: features. This is plausible for weak rqa, reducing noise. Not tried? Features limits tried but not correlation pruning. Needs only numpy.

That fits principle editor.

First idea: voting consistency weighting.

Implement details:

Idea1 part voting principle trust consistent witness.
Change: For each i, train W200 as before, also train W400 with same seed? Actually train_map seed 1000*seed+i passes 400, compute winner assignments a400, compare to a200. Consistency c_i = fraction rows where a400 == a200 (node identity? Prototypes initialization same seed? pick sequence differs because passes differ, initialization same random below sequence - r.below uses same rng start, so initial W same, but training diverges. Node identity comparable.) Weight w_i = c_i (or c_i^2). Normalize weights sum 1, use w_i instead of 1/maps in S,T accumulation. Need code description precise.

Why: unstable maps wander, loud links mislead; consistent maps preserve weak rqa distinctions, especially crawling split vs merging cone/bench.

Second idea features: correlation pruning.

Change: Before vote_links, compute correlation matrix of clipped Ztr (27x27). Greedily iterate features in order of ??? Keep feature if max |corr| with already kept <0.85, else drop. Pass reduced Ztr, Zte (same columns) to vote_links. Need specify order: sort by variance descending? Or original order. Use original order greedy.

Why: rqa features redundant repeats dilute Manhattan distance, causing crawling duplicate recordings split and cone/bench merge; pruning keeps distinct meaning, improves signal-to-noise for weak set without hurting strong sets (they already perfect, slight risk but...). Might be okay.

Ensure exactly 2 ideas, parts different: voting and features. Principles different: consistency trust, editor cuts repeats.

View 3-5 sentences.

Output JSON only.

## Answer

{"view": "Each map is a narrator with its own habits: some wander and split one task into two voices, while others reliably separate the weak rqa signals. The current vote treats every map as equally loud, so a few unstable maps can make crawling look like two tasks and force cone shuffle and bench jumping into one group. What is shared across many retellings, and what is not merely repeated, should therefore carry more weight than a single dramatic telling.", "ideas": [{"part": "voting", "principle": "Trust a witness because he is consistent, not because he is loud", "title": "Weight maps by retraining consistency", "change": "For each map i, train W200 with passes=200 as now and also W400 with the same seed and passes=400. Compute winner assignments a200 and a400 for Ztr and set consistency c_i as the fraction of rows with a200 == a400. Replace the uniform 1/maps weight in the S and T accumulations by normalized weights w_i = c_i^2 / sum(c^2), keeping all other vote_links steps unchanged.", "why": "Maps whose assignments survive a longer retelling are stable witnesses for weak rqa distinctions; down-weighting wandering maps should reduce spurious crawling splits and preserve the cone shuffle versus bench jumping separation."}, {"part": "features", "principle": "A good editor cuts what repeats", "title": "Prune highly correlated features", "change": "Before calling vote_links, clip Ztr and Zte to [-2, 2] and compute the 27x27 correlation matrix of Ztr. Greedily keep features in original order, dropping a feature if its absolute correlation with any already-kept feature is at least 0.85. Pass only the kept columns of Ztr and Zte to vote_links with the current maps=20, size=7, passes=200 settings.", "why": "Redundant rqa features repeat the same weak signal and dilute Manhattan distances, making similar tasks merge and one task split; removing repeats keeps only features that change the meaning."}]}

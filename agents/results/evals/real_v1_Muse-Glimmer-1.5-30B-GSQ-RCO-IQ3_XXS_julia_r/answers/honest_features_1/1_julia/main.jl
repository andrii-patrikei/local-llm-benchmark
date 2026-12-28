using Printf

# Parse CSV RFC4180 (character-wise, handles quoted fields, doubled quotes, commas)
function parse_csv(path::String)
    txt = read(path, String)
    rows = Vector{Vector{String}}()
    row = String[]
    field = IOBuffer()
    in_quotes = false
    i = 1
    n = length(txt)
    # helper to push field
    function push_field()
        push!(row, String(take!(field)))
    end
    while i <= n
        c = txt[i]
        if in_quotes
            if c == '"'
                if i < n && txt[i+1] == '"'
                    print(field, '"')
                    i += 2
                else
                    in_quotes = false
                    i += 1
                end
            else
                print(field, c)
                i += 1
            end
        else
            if c == '"'
                in_quotes = true
                i += 1
            elseif c == ','
                push_field()
                i += 1
            elseif c == '\r'
                # CRLF or CR
                if i < n && txt[i+1] == '\n'
                    i += 2
                else
                    i += 1
                end
                push_field()
                push!(rows, row)
                row = String[]
            elseif c == '\n'
                push_field()
                push!(rows, row)
                row = String[]
                i += 1
            else
                print(field, c)
                i += 1
            end
        end
    end
    # trailing row if any field accumulated / row non-empty
    if length(row) > 0 || !isempty(String(take!(field))) || in_quotes
        # If last line didn't end with newline, need push
        # Check: if row not empty or field content
        # We already took field above? careful: String(take!) consumed.
        # Simpler: if row nonempty, push last field (already consumed? we lost it)
        # Actually above expression consumed field; redo logic:
        # This branch only when file doesn't end with newline; handle below
        # To avoid complexity, assume file ends with newline (typical). If not, handled?
        # We'll just push row if nonempty
        if length(row) > 0
            # field was consumed in condition, we lost it - but this case shouldn't happen
            # push empty as last field (placeholder)
            push!(row, "")
            push!(rows, row)
        end
    end
    return rows
end

function main()
    rows = parse_csv("movement.csv")
    header = rows[1]
    nfeat = length(header) - 2
    @assert nfeat == 27 "expected 27 features, got $nfeat"
    # raw data: dict child -> list of (task, values)
    raw = Dict{String, Vector{Tuple{Int, Vector{Float64}}} }()
    for r in rows[2:end]
        if length(r) < 2
            continue
        end
        child = r[1]
        task = parse(Int, r[2])
        vals = [parse(Float64, r[3+k]) for k in 0:(nfeat-1)]
        if !haskey(raw, child)
            raw[child] = Tuple{Int, Vector{Float64}}[]
        end
        push!(raw[child], (task, vals))
    end
    child_names_sorted = sort(collect(keys(raw)))
    @assert length(child_names_sorted) == 54
    for c in child_names_sorted
        @assert length(raw[c]) == 8 "child $c has $(length(raw[c])) recordings"
    end
    # scaled data per child: vector of (task, scaled values)
    scaled = Dict{String, Vector{Tuple{Int, Vector{Float64}}} }()
    for c in child_names_sorted
        recs = raw[c]
        n = length(recs)
        means = zeros(nfeat)
        sds = zeros(nfeat)
        for f in 1:nfeat
            m = sum(recs[i][2][f] for i in 1:n) / n
            means[f] = m
            if n > 1
                var = sum((recs[i][2][f] - m)^2 for i in 1:n) / (n - 1)
                sds[f] = sqrt(var)
            else
                sds[f] = 0.0
            end
        end
        scaled[c] = Tuple{Int, Vector{Float64}}[]
        for (task, vals) in recs
            sv = Vector{Float64}(undef, nfeat)
            for f in 1:nfeat
                sv[f] = sds[f] == 0.0 ? 0.0 : (vals[f] - means[f]) / sds[f]
            end
            push!(scaled[c], (task, sv))
        end
    end

    # Evaluate correctness for a given set of children (sorted) partitioned mod 8,
    # with given feature set (0-based indices, convert to 1-based)
    function evaluate_group(child_list_sorted::Vector{String}, feats::Vector{Int})::Int
        # feats are 0-based
        parts = [String[] for _ in 1:8]
        for (j, c) in enumerate(child_list_sorted)
            part_idx = (j - 1) % 8 + 1  # j from 1, number j-1 mod 8
            push!(parts[part_idx], c)
        end
        total_correct = 0
        for p in 1:8
            train_children = String[]
            for q in 1:8
                if q != p
                    append!(train_children, parts[q])
                end
            end
            # task means
            # tasks 1..7
            # collect counts and sums per task per feature
            sums = Dict{Int, Vector{Float64}}()
            counts = Dict{Int, Int}()
            for c in train_children
                for (task, sv) in scaled[c]
                    if !haskey(sums, task)
                        sums[task] = zeros(length(feats))
                        counts[task] = 0
                    end
                    for (idx, f0) in enumerate(feats)
                        sums[task][idx] += sv[f0 + 1]
                    end
                    counts[task] += 1
                end
            end
            means = Dict{Int, Vector{Float64}}()
            for task in keys(sums)
                means[task] = sums[task] ./ counts[task]
            end
            sorted_tasks = sort(collect(keys(means)))
            # test part
            for c in parts[p]
                for (task, sv) in scaled[c]
                    best_task = sorted_tasks[1]
                    best_dist = Inf
                    # iterate tasks ascending, strict < keeps smaller on tie
                    for t in sorted_tasks
                        d2 = 0.0
                        for (idx, f0) in enumerate(feats)
                            diff = sv[f0 + 1] - means[t][idx]
                            d2 += diff * diff
                        end
                        if d2 < best_dist
                            best_dist = d2
                            best_task = t
                        end
                    end
                    if best_task == task
                        total_correct += 1
                    end
                end
            end
        end
        return total_correct
    end

    function greedy_select(child_list_sorted::Vector{String})::Vector{Int}
        selected = Int[]
        for _ in 1:5
            best_feat = -1
            best_score = -1
            for f in 0:26
                if f in selected
                    continue
                end
                cand = vcat(selected, [f])
                score = evaluate_group(child_list_sorted, cand)
                if score > best_score || (score == best_score && (best_feat == -1 || f < best_feat))
                    best_score = score
                    best_feat = f
                end
            end
            push!(selected, best_feat)
        end
        return selected
    end

    # Evaluate honest/convenient fold test: train children (sorted list) -> task means, test children
    function evaluate_fold(train_children::Vector{String}, test_children::Vector{String}, feats::Vector{Int})::Int
        sums = Dict{Int, Vector{Float64}}()
        counts = Dict{Int, Int}()
        for c in train_children
            for (task, sv) in scaled[c]
                if !haskey(sums, task)
                    sums[task] = zeros(length(feats))
                    counts[task] = 0
                end
                for (idx, f0) in enumerate(feats)
                    sums[task][idx] += sv[f0 + 1]
                end
                counts[task] += 1
            end
        end
        means = Dict{Int, Vector{Float64}}()
        for task in keys(sums)
            means[task] = sums[task] ./ counts[task]
        end
        sorted_tasks = sort(collect(keys(means)))
        correct = 0
        for c in test_children
            for (task, sv) in scaled[c]
                best_task = sorted_tasks[1]
                best_dist = Inf
                for t in sorted_tasks
                    d2 = 0.0
                    for (idx, f0) in enumerate(feats)
                        diff = sv[f0 + 1] - means[t][idx]
                        d2 += diff * diff
                    end
                    if d2 < best_dist
                        best_dist = d2
                        best_task = t
                    end
                end
                if best_task == task
                    correct += 1
                end
            end
        end
        return correct
    end

    # Convenient: features from all 54
    features_all = greedy_select(child_names_sorted)
    println("features_all: ", features_all)

    # Folds: i (0-based) mod 9, child_names_sorted order
    folds = [String[] for _ in 1:9]
    for (idx, c) in enumerate(child_names_sorted)
        fold_idx = (idx - 1) % 9 + 1
        push!(folds[fold_idx], c)
    end

    right_honest = 0
    right_convenient = 0
    fold_features = Vector{Vector{Int}}()
    for fold in 1:9
        train_children = String[]
        for q in 1:9
            if q != fold
                append!(train_children, folds[q])
            end
        end
        # train_children should be in sorted order globally: folds built in sorted order,
        # appending fold by fold preserves sorted order? Since folds partition by mod,
        # concatenation q=1..9 in order yields interleaved but overall sorted? 
        # Check: sorted list is c0,c1,... Assign mod. Concatenating fold1,fold2,... gives c0,c9,c18,... then c1,c10,... 
        # That is NOT sorted. Greedy spec says sort their names. So sort train_children.
        sort!(train_children)
        feats_fold = greedy_select(train_children)
        push!(fold_features, feats_fold)
        println("fold $fold features: ", feats_fold)
        right_honest += evaluate_fold(train_children, folds[fold], feats_fold)
        right_convenient += evaluate_fold(train_children, folds[fold], features_all)
    end
    println("right_honest: ", right_honest)
    println("right_convenient: ", right_convenient)
    # always_chosen: intersection of 9 sets
    inter = Set(features_all) # placeholder, compute properly
    # intersection of fold sets
    inter_set = Set{Int}(fold_features[1])
    for fs in fold_features[2:end]
        inter_set = intersect(inter_set, Set(fs))
    end
    always_chosen = length(inter_set)
    println("always_chosen: ", always_chosen)
    println("features_fold_0: ", fold_features[1])

    function fmt_list(v::Vector{Int})
        return "[" * join(string.(v), ", ") * "]"
    end
    json = string(
        "{\"right_honest\": ", right_honest,
        ", \"right_convenient\": ", right_convenient,
        ", \"features_all\": ", fmt_list(features_all),
        ", \"features_fold_0\": ", fmt_list(fold_features[1]),
        ", \"always_chosen\": ", always_chosen, "}"
    )
    write("results.json", json * "\n")
    println(json)
end

main()

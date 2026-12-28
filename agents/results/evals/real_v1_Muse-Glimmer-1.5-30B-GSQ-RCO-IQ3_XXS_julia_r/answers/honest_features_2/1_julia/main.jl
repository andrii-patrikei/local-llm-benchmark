using Printf

# RFC 4180 CSV parser
function parse_csv(path)
    txt = read(path, String)
    rows = Vector{Vector{String}}()
    cur_row = String[]
    cur_field = IOBuffer()
    in_quotes = false
    i = 1
    n = length(txt)
    # iterate bytes? Use characters via nextind
    idx = firstindex(txt)
    while idx <= lastindex(txt)
        c = txt[idx]
        if in_quotes
            if c == '"'
                if idx < lastindex(txt) && txt[nextind(txt, idx)] == '"'
                    print(cur_field, '"')
                    idx = nextind(txt, nextind(txt, idx))
                else
                    in_quotes = false
                    idx = nextind(txt, idx)
                end
            else
                print(cur_field, c)
                idx = nextind(txt, idx)
            end
        else
            if c == '"'
                in_quotes = true
                idx = nextind(txt, idx)
            elseif c == ','
                push!(cur_row, String(take!(cur_field)))
                idx = nextind(txt, idx)
            elseif c == '\r'
                # handle CRLF or CR
                push!(cur_row, String(take!(cur_field)))
                push!(rows, cur_row)
                cur_row = String[]
                if idx < lastindex(txt) && txt[nextind(txt, idx)] == '\n'
                    idx = nextind(txt, nextind(txt, idx))
                else
                    idx = nextind(txt, idx)
                end
            elseif c == '\n'
                push!(cur_row, String(take!(cur_field)))
                push!(rows, cur_row)
                cur_row = String[]
                idx = nextind(txt, idx)
            else
                print(cur_field, c)
                idx = nextind(txt, idx)
            end
        end
    end
    # trailing field/row if file doesn't end with newline
    if length(cur_row) > 0 || length(String(take!(cur_field))) > 0 || in_quotes
        # check: if last char was newline, cur_row empty and buffer empty -> skip
        # We already took buffer above; need careful: above take! consumed.
        # Simpler: only push if cur_row non-empty
        if length(cur_row) > 0
            push!(rows, cur_row)
        end
    end
    return rows
end

function main()
    rows = parse_csv("movement.csv")
    header = rows[1]
    @assert length(header) == 29 "header length $(length(header))" # child, task, 27 features
    data_rows = rows[2:end]
    @assert length(data_rows) == 432 "data rows $(length(data_rows))"

    children_raw = Vector{String}(undef, 432)
    tasks = Vector{Int}(undef, 432)
    X = Matrix{Float64}(undef, 432, 27)
    for (r, row) in enumerate(data_rows)
        @assert length(row) == 29
        children_raw[r] = row[1]
        tasks[r] = parse(Int, row[2])
        for f in 1:27
            X[r, f] = parse(Float64, row[2+f])
        end
    end

    # Scaling per child (all 8 recordings of that child)
    Xs = copy(X)
    # group indices by child name
    unique_children = sort(unique(children_raw))
    @assert length(unique_children) == 54
    for child in unique_children
        idxs = findall(==(child), children_raw)
        @assert length(idxs) == 8
        for f in 1:27
            vals = X[idxs, f]
            m = sum(vals) / 8.0
            # sample std n-1
            ss = sum((v - m)^2 for v in vals)
            sd = sqrt(ss / 7.0)
            if sd == 0.0
                for ii in idxs
                    Xs[ii, f] = 0.0
                end
            else
                for ii in idxs
                    Xs[ii, f] = (X[ii, f] - m) / sd
                end
            end
        end
    end

    # Map child -> row indices
    child_to_rows = Dict{String, Vector{Int}}()
    for child in unique_children
        child_to_rows[child] = findall(==(child), children_raw)
    end

    # Prediction: given training row indices, test row indices, feature set (1-based internal)
    function predict_and_count(train_idx, test_idx, feats)
        # feats: Vector{Int} (1-based feature indices), non-empty
        # task means 1..7
        # counts per task
        counts = zeros(Int, 7)
        sums = zeros(Float64, 7, length(feats))
        for ii in train_idx
            t = tasks[ii]
            counts[t] += 1
            for (k, f) in enumerate(feats)
                sums[t, k] += Xs[ii, f]
            end
        end
        means = zeros(Float64, 7, length(feats))
        for t in 1:7
            if counts[t] > 0
                for k in 1:length(feats)
                    means[t, k] = sums[t, k] / counts[t]
                end
            end
        end
        correct = 0
        for ii in test_idx
            best_task = 1
            best_dist = Inf
            for t in 1:7
                # Euclidean distance squared (monotonic)
                d = 0.0
                for (k, f) in enumerate(feats)
                    diff = Xs[ii, f] - means[t, k]
                    d += diff * diff
                end
                if d < best_dist  # strict: tie keeps smaller task
                    best_dist = d
                    best_task = t
                end
            end
            if best_task == tasks[ii]
                correct += 1
            end
        end
        return correct
    end

    # Score for a feature set over a group (sorted child names), parts mod 8
    function score_group(group_children, feats)
        # group_children assumed sorted
        parts = Vector{Int}(undef, length(group_children))
        for (j, _) in enumerate(group_children)
            parts[j] = (j - 1) % 8  # j from 1, number j0=j-1
        end
        total = 0
        for p in 0:7
            train_children = [c for (j, c) in enumerate(group_children) if parts[j] != p]
            test_children = [c for (j, c) in enumerate(group_children) if parts[j] == p]
            if isempty(test_children)
                continue
            end
            train_idx = Int[]
            test_idx = Int[]
            for c in train_children
                append!(train_idx, child_to_rows[c])
            end
            for c in test_children
                append!(test_idx, child_to_rows[c])
            end
            total += predict_and_count(train_idx, test_idx, feats)
        end
        return total
    end

    function select_features(group_children)
        sorted_group = sort(group_children)
        chosen = Int[]  # 1-based
        for _ in 1:5
            best_f = -1
            best_score = -1
            for f in 1:27
                if f in chosen
                    continue
                end
                cand = vcat(chosen, [f])
                s = score_group(sorted_group, cand)
                if s > best_score
                    best_score = s
                    best_f = f
                end
            end
            push!(chosen, best_f)
        end
        return chosen  # 1-based
    end

    # Convenient: select once with all 54
    all_children = sort(unique_children)
    feats_all_1based = select_features(all_children)
    features_all = [f - 1 for f in feats_all_1based]

    # Folds mod 9 over sorted all children
    fold_of = Dict{String, Int}()
    for (i, c) in enumerate(all_children)
        fold_of[c] = (i - 1) % 9
    end

    # Honest
    right_honest = 0
    honest_fold_features = Vector{Vector{Int}}()  # 0-based per fold
    for fold in 0:8
        train_children = [c for c in all_children if fold_of[c] != fold]
        test_children = [c for c in all_children if fold_of[c] == fold]
        feats = select_features(train_children)  # 1-based
        push!(honest_fold_features, [f - 1 for f in feats])
        train_idx = Int[]
        test_idx = Int[]
        for c in train_children
            append!(train_idx, child_to_rows[c])
        end
        for c in test_children
            append!(test_idx, child_to_rows[c])
        end
        right_honest += predict_and_count(train_idx, test_idx, feats)
    end
    features_fold_0 = honest_fold_features[1]

    # Convenient evaluation with same folds, fixed features
    right_convenient = 0
    for fold in 0:8
        train_children = [c for c in all_children if fold_of[c] != fold]
        test_children = [c for c in all_children if fold_of[c] == fold]
        train_idx = Int[]
        test_idx = Int[]
        for c in train_children
            append!(train_idx, child_to_rows[c])
        end
        for c in test_children
            append!(test_idx, child_to_rows[c])
        end
        right_convenient += predict_and_count(train_idx, test_idx, feats_all_1based)
    end

    # always_chosen: intersection of all 9 honest fold sets
    common = Set(honest_fold_features[1])
    for s in honest_fold_features[2:end]
        common = intersect(common, Set(s))
    end
    always_chosen = length(common)

    println("right_honest=$right_honest")
    println("right_convenient=$right_convenient")
    println("features_all=$features_all")
    println("features_fold_0=$features_fold_0")
    println("honest folds: $honest_fold_features")
    println("always_chosen=$always_chosen")

    # Write results.json manually (no JSON package needed)
    json = string(
        "{\"right_honest\": $right_honest, ",
        "\"right_convenient\": $right_convenient, ",
        "\"features_all\": [", join(features_all, ", "), "], ",
        "\"features_fold_0\": [", join(features_fold_0, ", "), "], ",
        "\"always_chosen\": $always_chosen}"
    )
    write("results.json", json * "\n")
end

main()

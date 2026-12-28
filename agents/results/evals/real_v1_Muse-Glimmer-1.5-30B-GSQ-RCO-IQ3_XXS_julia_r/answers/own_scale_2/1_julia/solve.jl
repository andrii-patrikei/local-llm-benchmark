using Printf

function parse_csv(path)
    txt = read(path, String)
    rows = Vector{Vector{String}}()
    row = String[]
    field = IOBuffer()
    in_quotes = false
    i = 1
    n = length(txt)
    # iterate over bytes/chars; file is ASCII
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
                push!(row, String(take!(field)))
                i += 1
            elseif c == '\r'
                # handle CRLF
                if i < n && txt[i+1] == '\n'
                    i += 2
                else
                    i += 1
                end
                push!(row, String(take!(field)))
                push!(rows, row)
                row = String[]
            elseif c == '\n'
                push!(row, String(take!(field)))
                push!(rows, row)
                row = String[]
                i += 1
            else
                print(field, c)
                i += 1
            end
        end
    end
    # trailing row if file doesn't end with newline
    if !isempty(row) || position(field) > 0
        # only if there was pending data
        if position(field) > 0 || !isempty(row)
            push!(row, String(take!(field)))
            push!(rows, row)
        end
    end
    return rows
end

function mean_std_sample(x)
    n = length(x)
    m = sum(x) / n
    # sample std (n-1)
    s = sqrt(sum((x .- m).^2) / (n - 1))
    return m, s
end

function main()
    rows = parse_csv("movement.csv")
    header = rows[1]
    data = rows[2:end]
    @assert length(header) == 29
    @assert length(data) == 432

    child_names_sorted = sort(unique([r[1] for r in data]))
    @assert length(child_names_sorted) == 54
    child_index = Dict(name => i for (i, name) in enumerate(child_names_sorted)) # 1-based internal; number = i-1
    # arrays
    N = length(data)
    F = 27
    X = zeros(Float64, N, F)
    tasks = zeros(Int, N)
    child_num = zeros(Int, N) # 0-based number
    for (idx, r) in enumerate(data)
        @assert length(r) == 29
        tasks[idx] = parse(Int, r[2])
        child_num[idx] = child_index[r[1]] - 1
        for j in 1:F
            X[idx, j] = parse(Float64, r[2+j])
        end
    end

    # per-child own scaling (computed once, independent of fold)
    own_scaled = zeros(Float64, N, F)
    for cnum in 0:53
        idxs = findall(==(cnum), child_num)
        @assert length(idxs) == 8
        for j in 1:F
            vals = X[idxs, j]
            m, s = mean_std_sample(vals)
            if s == 0.0
                own_scaled[idxs, j] .= 0.0
            else
                own_scaled[idxs, j] .= (vals .- m) ./ s
            end
        end
    end

    function predict_centroids(train_idx, test_idx, scaled_matrix)
        # centroids per task 1..7
        centroids = zeros(Float64, 7, F)
        counts = zeros(Int, 7)
        for idx in train_idx
            t = tasks[idx]
            centroids[t, :] .+= scaled_matrix[idx, :]
            counts[t] += 1
        end
        for t in 1:7
            @assert counts[t] > 0
            centroids[t, :] ./= counts[t]
        end
        preds = zeros(Int, length(test_idx))
        for (k, idx) in enumerate(test_idx)
            best_task = 1
            best_dist = Inf
            for t in 1:7
                d = 0.0
                for j in 1:F
                    diff = scaled_matrix[idx, j] - centroids[t, j]
                    d += diff * diff
                end
                if d < best_dist  # strict: tie keeps smaller task
                    best_dist = d
                    best_task = t
                end
            end
            preds[k] = best_task
        end
        return preds
    end

    right_common = 0
    right_own = 0
    correct_common_by_child = Dict{Int,Int}()
    correct_own_by_child = Dict{Int,Int}()
    for c in 0:53
        correct_common_by_child[c] = 0
        correct_own_by_child[c] = 0
    end
    pair_counts = Dict{Tuple{Int,Int},Int}()
    for a in 1:7, b in a+1:7
        pair_counts[(a,b)] = 0
    end

    for fold in 0:8
        test_mask = (child_num .% 9) .== fold
        train_idx = findall(.~test_mask)
        test_idx = findall(test_mask)

        # common scaling from training
        means = zeros(Float64, F)
        sds = zeros(Float64, F)
        for j in 1:F
            m, s = mean_std_sample(X[train_idx, j])
            means[j] = m
            sds[j] = s
        end
        common_scaled = zeros(Float64, N, F)
        for idx in train_idx
            common_scaled[idx, :] .= (X[idx, :] .- means) ./ sds
        end
        for idx in test_idx
            common_scaled[idx, :] .= (X[idx, :] .- means) ./ sds
        end
        # Note: train/test only; all indices are either train or test

        preds_common = predict_centroids(train_idx, test_idx, common_scaled)
        preds_own = predict_centroids(train_idx, test_idx, own_scaled)

        for (k, idx) in enumerate(test_idx)
            if preds_common[k] == tasks[idx]
                right_common += 1
                correct_common_by_child[child_num[idx]] += 1
            else
                a, b = sort((tasks[idx], preds_common[k]))
                pair_counts[(a, b)] += 1
            end
            if preds_own[k] == tasks[idx]
                right_own += 1
                correct_own_by_child[child_num[idx]] += 1
            end
        end
    end

    children_better = count(c -> correct_own_by_child[c] > correct_common_by_child[c], 0:53)
    children_worse = count(c -> correct_own_by_child[c] < correct_common_by_child[c], 0:53)

    # mixed_up: max count, tie smaller first then smaller second
    best_pair = (1, 2)
    best_count = -1
    for a in 1:7
        for b in a+1:7
            cnt = pair_counts[(a, b)]
            if cnt > best_count
                best_count = cnt
                best_pair = (a, b)
            end
        end
    end
    mixed_up = [best_pair[1], best_pair[2], best_count]

    # write results.json (integers, no rounding)
    json = string(
        "{\"right_common\": ", right_common,
        ", \"right_own\": ", right_own,
        ", \"children_better\": ", children_better,
        ", \"children_worse\": ", children_worse,
        ", \"mixed_up\": [", mixed_up[1], ", ", mixed_up[2], ", ", mixed_up[3], "]",
        "}"
    )
    write("results.json", json)
    println(json)
end

main()

using Printf

function parse_csv(path::String)
    s = read(path, String)
    rows = Vector{Vector{String}}()
    i = 1
    n = length(s)
    while i <= n
        # skip empty trailing newline
        if s[i] == '\n' || s[i] == '\r'
            i += 1
            continue
        end
        row = String[]
        while true
            field = IOBuffer()
            if i <= n && s[i] == '"'
                i += 1
                while i <= n
                    if s[i] == '"'
                        if i + 1 <= n && s[i+1] == '"'
                            print(field, '"')
                            i += 2
                        else
                            i += 1
                            break
                        end
                    else
                        print(field, s[i])
                        i += 1
                    end
                end
            else
                while i <= n && s[i] != ',' && s[i] != '\n' && s[i] != '\r'
                    print(field, s[i])
                    i += 1
                end
            end
            push!(row, String(take!(field)))
            if i <= n && s[i] == ','
                i += 1
                continue
            elseif i <= n && (s[i] == '\n' || s[i] == '\r')
                if s[i] == '\r' && i + 1 <= n && s[i+1] == '\n'
                    i += 2
                else
                    i += 1
                end
                break
            else
                break
            end
        end
        push!(rows, row)
    end
    return rows
end

function combinations(n::Int, k::Int)
    # returns Vector of Vector{Int} (1-based indices)
    res = Vector{Vector{Int}}()
    if k == 0
        return [Int[]]
    end
    idx = collect(1:k)
    while true
        push!(res, copy(idx))
        # find rightmost incrementable
        j = k
        while j >= 1 && idx[j] == n - k + j
            j -= 1
        end
        if j == 0
            break
        end
        idx[j] += 1
        for t in (j+1):k
            idx[t] = idx[t-1] + 1
        end
    end
    return res
end

function mean_sd(vals::Vector{Float64})
    n = length(vals)
    m = sum(vals) / n
    if n <= 1
        return m, 0.0
    end
    v = sum((x - m)^2 for x in vals) / (n - 1)
    return m, sqrt(v)
end

function scale_subset(X::Vector{Vector{Float64}}, idx::Vector{Int})
    # X: rows (recordings), each 27 features; scale using idx subset only
    k = length(idx)
    F = 27
    means = Vector{Float64}(undef, F)
    sds = Vector{Float64}(undef, F)
    for f in 1:F
        vals = [X[r][f] for r in idx]
        means[f], sds[f] = mean_sd(vals)
    end
    scaled = Vector{Vector{Float64}}(undef, k)
    for (pos, r) in enumerate(idx)
        scaled[pos] = Vector{Float64}(undef, F)
        for f in 1:F
            scaled[pos][f] = sds[f] == 0.0 ? 0.0 : (X[r][f] - means[f]) / sds[f]
        end
    end
    return scaled
end

function classify(scaled::Vector{Float64}, prototypes::Matrix{Float64})
    # prototypes[task, feature] task 1..7
    best_task = 1
    best_dist = Inf
    for t in 1:7
        d = 0.0
        for f in 1:27
            diff = scaled[f] - prototypes[t, f]
            d += diff * diff
        end
        if d < best_dist
            best_dist = d
            best_task = t
        end
    end
    return best_task
end

function main()
    rows = parse_csv("movement.csv")
    # header first row
    data_rows = rows[2:end]
    # group by child preserving file order
    children_dict = Dict{String, Vector{Tuple{Int, Vector{Float64}}}}()
    for r in data_rows
        child = r[1]
        task = parse(Int, r[2])
        feats = [parse(Float64, r[j]) for j in 3:29]
        if !haskey(children_dict, child)
            children_dict[child] = Tuple{Int, Vector{Float64}}[]
        end
        push!(children_dict[child], (task, feats))
    end
    child_names = sort(collect(keys(children_dict)))
    @assert length(child_names) == 54
    for c in child_names
        @assert length(children_dict[c]) == 8
    end
    # child index 0-based
    correct_own = zeros(Int, 8) # indexed by k, use 2..8
    total_own = zeros(Int, 8)
    correct_common = 0

    for fold in 0:8
        train_names = [c for (i, c) in enumerate(child_names) if (i - 1) % 9 != fold]
        test_names = [c for (i, c) in enumerate(child_names) if (i - 1) % 9 == fold]
        # ----- own scale prototypes -----
        proto_own = zeros(Float64, 7, 27)
        counts_own = zeros(Int, 7)
        for c in train_names
            recs = children_dict[c]
            X = [r[2] for r in recs]
            scaled = scale_subset(X, collect(1:8))
            for (pos, rec) in enumerate(recs)
                t = rec[1]
                counts_own[t] += 1
                for f in 1:27
                    proto_own[t, f] += scaled[pos][f]
                end
            end
        end
        for t in 1:7
            proto_own[t, :] ./= counts_own[t]
        end
        # ----- common scale prototypes -----
        all_train_X = Vector{Vector{Float64}}()
        all_train_tasks = Int[]
        for c in train_names
            for rec in children_dict[c]
                push!(all_train_X, rec[2])
                push!(all_train_tasks, rec[1])
            end
        end
        cm = Vector{Float64}(undef, 27)
        csd = Vector{Float64}(undef, 27)
        for f in 1:27
            cm[f], csd[f] = mean_sd([x[f] for x in all_train_X])
        end
        proto_common = zeros(Float64, 7, 27)
        counts_common = zeros(Int, 7)
        for (pos, rec) in enumerate(all_train_X)
            t = all_train_tasks[pos]
            counts_common[t] += 1
            for f in 1:27
                val = csd[f] == 0.0 ? 0.0 : (rec[f] - cm[f]) / csd[f]
                proto_common[t, f] += val
            end
        end
        for t in 1:7
            proto_common[t, :] ./= counts_common[t]
        end
        # ----- test -----
        for c in test_names
            recs = children_dict[c]
            X = [r[2] for r in recs]
            # common
            for (pos, rec) in enumerate(recs)
                scaled = Vector{Float64}(undef, 27)
                for f in 1:27
                    scaled[f] = csd[f] == 0.0 ? 0.0 : (X[pos][f] - cm[f]) / csd[f]
                end
                if classify(scaled, proto_common) == rec[1]
                    correct_common += 1
                end
            end
            # own
            for k in 2:8
                for combo in combinations(8, k)
                    scaled_subset = scale_subset(X, combo)
                    for (pos, ridx) in enumerate(combo)
                        total_own[k] += 1
                        if classify(scaled_subset[pos], proto_own) == recs[ridx][1]
                            correct_own[k] += 1
                        end
                    end
                end
            end
        end
    end
    share_own = [correct_own[k] / total_own[k] for k in 2:8]
    share_common = correct_common / 432
    enough = 9
    for k in 2:8
        if all(share_own[j - 1] > share_common for j in k:8)
            enough = k
            break
        end
    end
    right_with_3 = correct_own[3]
    # write JSON
    open("results.json", "w") do io
        print(io, "{")
        print(io, "\"share_own\": [")
        for (idx, v) in enumerate(share_own)
            if idx > 1
                print(io, ", ")
            end
            print(io, @sprintf("%.17g", v))
        end
        print(io, "], ")
        print(io, "\"share_common\": ", @sprintf("%.17g", share_common), ", ")
        print(io, "\"enough\": ", enough, ", ")
        print(io, "\"right_with_3\": ", right_with_3)
        print(io, "}")
    end
    println("share_own = ", share_own)
    println("share_common = ", share_common)
    println("enough = ", enough)
    println("right_with_3 = ", right_with_3)
    println("correct_own = ", correct_own)
    println("total_own = ", total_own)
    println("correct_common = ", correct_common)
end

main()

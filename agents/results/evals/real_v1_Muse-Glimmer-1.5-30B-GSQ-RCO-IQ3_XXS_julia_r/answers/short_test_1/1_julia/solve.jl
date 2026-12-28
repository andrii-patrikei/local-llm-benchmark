function parse_csv(path::String)
    text = read(path, String)
    rows = Vector{Vector{String}}()
    row = Vector{String}()
    field = IOBuffer()
    in_quotes = false
    i = 1
    n = length(text)
    # iterate bytes; file is ASCII
    while i <= n
        c = text[i]
        if in_quotes
            if c == '"'
                if i < n && text[i+1] == '"'
                    write(field, '"')
                    i += 2
                else
                    in_quotes = false
                    i += 1
                end
            else
                write(field, c)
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
                if i < n && text[i+1] == '\n'
                    i += 1
                end
                push!(row, String(take!(field)))
                push!(rows, row)
                row = Vector{String}()
                i += 1
            elseif c == '\n'
                push!(row, String(take!(field)))
                push!(rows, row)
                row = Vector{String}()
                i += 1
            else
                write(field, c)
                i += 1
            end
        end
    end
    # trailing field/row if file doesn't end with newline
    if !isempty(row) || field.ptr > 1
        push!(row, String(take!(field)))
        push!(rows, row)
    end
    return rows
end

function scale_rows(X::Vector{Vector{Float64}}) # rows, per-feature mean/sample std over rows
    m = length(X)
    p = length(X[1])
    means = zeros(p)
    for j in 1:p
        s = 0.0
        for r in 1:m
            s += X[r][j]
        end
        means[j] = s / m
    end
    stds = zeros(p)
    if m > 1
        for j in 1:p
            ss = 0.0
            for r in 1:m
                d = X[r][j] - means[j]
                ss += d * d
            end
            stds[j] = sqrt(ss / (m - 1))
        end
    end
    Y = Vector{Vector{Float64}}(undef, m)
    for r in 1:m
        y = Vector{Float64}(undef, p)
        for j in 1:p
            y[j] = stds[j] == 0.0 ? 0.0 : (X[r][j] - means[j]) / stds[j]
        end
        Y[r] = y
    end
    return Y
end

function scale_with_stats(X::Vector{Vector{Float64}}, means::Vector{Float64}, stds::Vector{Float64})
    Y = Vector{Vector{Float64}}(undef, length(X))
    for r in 1:length(X)
        y = Vector{Float64}(undef, length(means))
        for j in 1:length(means)
            y[j] = stds[j] == 0.0 ? 0.0 : (X[r][j] - means[j]) / stds[j]
        end
        Y[r] = y
    end
    return Y
end

function mean_std(X::Vector{Vector{Float64}})
    m = length(X); p = length(X[1])
    means = zeros(p)
    for j in 1:p
        s = 0.0
        for r in 1:m; s += X[r][j]; end
        means[j] = s / m
    end
    stds = zeros(p)
    if m > 1
        for j in 1:p
            ss = 0.0
            for r in 1:m
                d = X[r][j] - means[j]; ss += d*d
            end
            stds[j] = sqrt(ss / (m - 1))
        end
    end
    return means, stds
end

function prototypes(scaled::Vector{Vector{Float64}}, tasks::Vector{Int})
    p = length(scaled[1])
    sums = zeros(7, p)
    counts = zeros(Int, 7)
    for idx in 1:length(scaled)
        t = tasks[idx]
        counts[t] += 1
        for j in 1:p
            sums[t, j] += scaled[idx][j]
        end
    end
    proto = zeros(7, p)
    for t in 1:7
        for j in 1:p
            proto[t, j] = counts[t] > 0 ? sums[t, j] / counts[t] : 0.0
        end
    end
    return proto
end

function classify(y::Vector{Float64}, proto::Matrix{Float64})
    best_task = 1
    best_dist = Inf
    for t in 1:7
        d = 0.0
        for j in 1:length(y)
            diff = y[j] - proto[t, j]
            d += diff * diff
        end
        if d < best_dist  # strict: ties keep smaller task
            best_dist = d
            best_task = t
        end
    end
    return best_task
end

function combinations(n::Int, k::Int)
    # returns vector of tuples
    result = Vector{Vector{Int}}()
    idx = collect(1:k)
    while true
        push!(result, copy(idx))
        # find position to increment
        pos = k
        while pos >= 1 && idx[pos] == n - k + pos
            pos -= 1
        end
        if pos == 0
            break
        end
        idx[pos] += 1
        for q in (pos+1):k
            idx[q] = idx[q-1] + 1
        end
    end
    return result
end

function main()
    rows = parse_csv("movement.csv")
    header = rows[1]
    @assert length(header) == 29
    data = rows[2:end]
    @assert length(data) == 432

    # group by child, preserve file order within child
    child_names = sort(unique([r[1] for r in data]))
    @assert length(child_names) == 54
    # map child -> indices (in data order)
    child_data = Dict{String, Tuple{Vector{Vector{Float64}}, Vector{Int}}}()
    for name in child_names
        X = Vector{Vector{Float64}}()
        tasks = Int[]
        for r in data
            if r[1] == name
                push!(X, [parse(Float64, v) for v in r[3:end]])
                push!(tasks, parse(Int, r[2]))
            end
        end
        child_data[name] = (X, tasks)
    end
    for name in child_names
        @assert length(child_data[name][1]) == 8
    end

    fold_of = Dict{String, Int}()
    for (i, name) in enumerate(child_names)
        fold_of[name] = (i - 1) % 9  # 0-based number mod 9
    end

    # ---- Common scale ----
    common_correct = 0
    for fold in 0:8
        train_children = [name for name in child_names if fold_of[name] != fold]
        test_children = [name for name in child_names if fold_of[name] == fold]
        train_X = Vector{Vector{Float64}}()
        train_tasks = Int[]
        for name in train_children
            X, tasks = child_data[name]
            append!(train_X, X)
            append!(train_tasks, tasks)
        end
        @assert length(train_X) == 384
        means, stds = mean_std(train_X)
        scaled_train = scale_with_stats(train_X, means, stds)
        proto = prototypes(scaled_train, train_tasks)
        for name in test_children
            X, tasks = child_data[name]
            scaled = scale_with_stats(X, means, stds)
            for (idx, y) in enumerate(scaled)
                if classify(y, proto) == tasks[idx]
                    common_correct += 1
                end
            end
        end
    end
    share_common = common_correct / 432.0

    # ---- Own scale ----
    correct_own = Dict{Int, Int}()
    total_own = Dict{Int, Int}()
    for k in 2:8
        correct_own[k] = 0
        total_own[k] = 0
    end
    for fold in 0:8
        train_children = [name for name in child_names if fold_of[name] != fold]
        test_children = [name for name in child_names if fold_of[name] == fold]
        # scaled training per child (own scale, all 8)
        scaled_train = Vector{Vector{Float64}}()
        train_tasks = Int[]
        for name in train_children
            X, tasks = child_data[name]
            append!(scaled_train, scale_rows(X))
            append!(train_tasks, tasks)
        end
        proto = prototypes(scaled_train, train_tasks)
        for name in test_children
            X, tasks = child_data[name]
            for k in 2:8
                for comb in combinations(8, k)
                    subset_X = [X[i] for i in comb]
                    scaled = scale_rows(subset_X)
                    for (pos, y) in enumerate(scaled)
                        total_own[k] += 1
                        if classify(y, proto) == tasks[comb[pos]]
                            correct_own[k] += 1
                        end
                    end
                end
            end
        end
    end
    share_own = [correct_own[k] / total_own[k] for k in 2:8]
    right_with_3 = correct_own[3]

    enough = nothing
    for k in 2:8
        ok = true
        for j in k:8
            if !(share_own[j - 1] > share_common) # j-1 index in list: k=2 -> 1
                ok = false
            end
        end
        if ok
            enough = k
            break
        end
    end
    @assert enough !== nothing

    # write JSON manually with full precision (repr)
    function fmt(x::Float64)
        return repr(x)
    end
    json = "{\"share_own\": [" * join([fmt(x) for x in share_own], ", ") *
           "], \"share_common\": " * fmt(share_common) *
           ", \"enough\": " * string(enough) *
           ", \"right_with_3\": " * string(right_with_3) * "}"
    write("results.json", json)
    println(json)
end

main()

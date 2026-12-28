using Printf

function parse_csv_line(line::AbstractString)
    fields = String[]
    buf = IOBuffer()
    inq = false
    i = 1
    L = length(line)
    while i <= L
        c = line[i]
        if inq
            if c == '"'
                if i < L && line[i+1] == '"'
                    print(buf, '"')
                    i += 2
                else
                    inq = false
                    i += 1
                end
            else
                print(buf, c)
                i += 1
            end
        else
            if c == '"'
                inq = true
                i += 1
            elseif c == ','
                push!(fields, String(take!(buf)))
                i += 1
            else
                print(buf, c)
                i += 1
            end
        end
    end
    push!(fields, String(take!(buf)))
    return fields
end

function load_data(path)
    lines = readlines(path)
    # strip possible trailing \r
    children = String[]
    tasks = Int[]
    raw = Float64[] # will build matrix below
    rows = Vector{Float64}[]
    for idx in 2:length(lines)
        line = strip(lines[idx])
        isempty(line) && continue
        f = parse_csv_line(line)
        # expect 29 fields
        push!(children, f[1])
        push!(tasks, parse(Int, strip(f[2])))
        row = Float64[]
        for j in 3:length(f)
            push!(row, parse(Float64, strip(f[j])))
        end
        push!(rows, row)
    end
    n = length(rows)
    d = length(rows[1])
    X = Matrix{Float64}(undef, n, d)
    for i in 1:n
        for j in 1:d
            X[i,j] = rows[i][j]
        end
    end
    return children, tasks, X
end

function scale_data(children, X)
    n, d = size(X)
    Xs = zeros(Float64, n, d)
    # group indices by child name
    groups = Dict{String, Vector{Int}}()
    for i in 1:n
        if !haskey(groups, children[i])
            groups[children[i]] = Int[]
        end
        push!(groups[children[i]], i)
    end
    for (_, idxs) in groups
        m = length(idxs)
        for j in 1:d
            meanv = sum(X[idx, j] for idx in idxs) / m
            if m > 1
                ss = sum((X[idx, j] - meanv)^2 for idx in idxs)
                sd = sqrt(ss / (m - 1))
            else
                sd = 0.0
            end
            if sd == 0.0
                for idx in idxs
                    Xs[idx, j] = 0.0
                end
            else
                for idx in idxs
                    Xs[idx, j] = (X[idx, j] - meanv) / sd
                end
            end
        end
    end
    return Xs
end

# node coords: node 0-based i, row = div(i,5), col = rem(i,5)
function train_som(Xsub)
    n, d = size(Xsub)
    prototypes = Matrix{Float64}(undef, 25, d)
    for i in 0:24
        idx = floor(Int, i * n / 25) + 1  # 0-based recording number -> 1-based Julia index
        for j in 1:d
            prototypes[i+1, j] = Xsub[idx, j]
        end
    end
    # grid distances precompute 25x25
    grid_dist = Matrix{Float64}(undef, 25, 25)
    for a in 0:24
        for b in 0:24
            dr = div(a, 5) - div(b, 5)
            dc = rem(a, 5) - rem(b, 5)
            grid_dist[a+1, b+1] = sqrt(Float64(dr*dr + dc*dc))
        end
    end
    winners = Vector{Int}(undef, n)
    for t in 0:49
        s = 2.5 - 2.0 * t / 49.0
        # winners
        for rec in 1:n
            best_dist = Inf
            best_node = 0 # 0-based
            for node in 0:24
                dist2 = 0.0
                for j in 1:d
                    diff = Xsub[rec, j] - prototypes[node+1, j]
                    dist2 += diff * diff
                end
                # tie: smaller node; iterate increasing, only replace if strictly smaller
                if dist2 < best_dist
                    best_dist = dist2
                    best_node = node
                end
            end
            winners[rec] = best_node
        end
        # renew all simultaneously
        new_proto = Matrix{Float64}(undef, 25, d)
        denom = 2.0 * s * s
        for node in 0:24
            wsum = 0.0
            acc = zeros(Float64, d)
            for rec in 1:n
                dd = grid_dist[node+1, winners[rec]+1]
                w = exp(-(dd*dd) / denom)
                wsum += w
                for j in 1:d
                    acc[j] += w * Xsub[rec, j]
                end
            end
            for j in 1:d
                new_proto[node+1, j] = acc[j] / wsum
            end
        end
        prototypes = new_proto
    end
    return prototypes
end

function winner_and_dist(X, prototypes, rec)
    d = size(X, 2)
    best_dist = Inf
    best_node = 0
    for node in 0:24
        dist2 = 0.0
        for j in 1:d
            diff = X[rec, j] - prototypes[node+1, j]
            dist2 += diff * diff
        end
        if dist2 < best_dist
            best_dist = dist2
            best_node = node
        end
    end
    return best_node, sqrt(best_dist)
end

function winners_all(X, prototypes)
    n = size(X, 1)
    wins = Vector{Int}(undef, n)
    dists = Vector{Float64}(undef, n)
    for rec in 1:n
        w, dd = winner_and_dist(X, prototypes, rec)
        wins[rec] = w
        dists[rec] = dd
    end
    return wins, dists
end

function best_and_second(X, prototypes, rec)
    d = size(X, 2)
    # collect distances, choose best and second by (dist, node)
    best_node = -1; best_dist = Inf
    second_node = -1; second_dist = Inf
    for node in 0:24
        dist2 = 0.0
        for j in 1:d
            diff = X[rec, j] - prototypes[node+1, j]
            dist2 += diff * diff
        end
        dist = sqrt(dist2)
        if dist < best_dist || (dist == best_dist && (best_node == -1 || node < best_node))
            # shift current best to second
            second_node = best_node
            second_dist = best_dist
            best_node = node
            best_dist = dist
        elseif dist < second_dist || (dist == second_dist && (second_node == -1 || node < second_node))
            second_node = node
            second_dist = dist
        end
    end
    return best_node, second_node
end

function majority_task(wins, tasks)
    # returns array size 25 with 0 = none, else task (1..7)
    result = zeros(Int, 25)
    for node in 0:24
        counts = zeros(Int, 8) # task 1..7 index task
        for rec in 1:length(wins)
            if wins[rec] == node
                counts[tasks[rec]] += 1
            end
        end
        if sum(counts) == 0
            result[node+1] = 0
        else
            best_task = 1
            best_cnt = counts[1]
            for tk in 2:7
                if counts[tk] > best_cnt
                    best_cnt = counts[tk]
                    best_task = tk
                end
            end
            result[node+1] = best_task
        end
    end
    return result
end

# Clustering into 7 groups
function cluster_groups(prototypes)
    # groups: Vector of Vector{Int} node indices 0-based
    groups = [Vector{Int}([i]) for i in 0:24]
    # precompute pairwise Euclidean distances between nodes
    pd = Matrix{Float64}(undef, 25, 25)
    d = size(prototypes, 2)
    for a in 0:24
        for b in 0:24
            if a == b
                pd[a+1, b+1] = 0.0
            else
                s2 = 0.0
                for j in 1:d
                    diff = prototypes[a+1, j] - prototypes[b+1, j]
                    s2 += diff*diff
                end
                pd[a+1, b+1] = sqrt(s2)
            end
        end
    end
    while length(groups) > 7
        best_avg = Inf
        best_pair = (-1, -1) # indices into groups array (1-based positions)
        best_min_pair = (typemax(Int), typemax(Int))
        # groups are kept sorted by min node? Ensure ordering by min.
        # Sort groups by min each iteration for deterministic tie handling.
        sort!(groups, by = g -> minimum(g))
        for a in 1:length(groups)
            for b in a+1:length(groups)
                # average distance
                total = 0.0
                cnt = 0
                for na in groups[a]
                    for nb in groups[b]
                        total += pd[na+1, nb+1]
                        cnt += 1
                    end
                end
                avg = total / cnt
                min_pair = (minimum(groups[a]), minimum(groups[b]))
                if avg < best_avg || (avg == best_avg && min_pair < best_min_pair)
                    best_avg = avg
                    best_pair = (a, b)
                    best_min_pair = min_pair
                end
            end
        end
        # merge best_pair
        merged = vcat(groups[best_pair[1]], groups[best_pair[2]])
        # remove b then a (descending)
        deleteat!(groups, best_pair[2])
        deleteat!(groups, best_pair[1])
        push!(groups, merged)
        sort!(groups, by = g -> minimum(g))
    end
    return groups
end

function main()
    children, tasks, Xraw = load_data("movement.csv")
    Xs = scale_data(children, Xraw)
    n = length(children)

    # Part 1
    proto1 = train_som(Xs)
    wins1, dists1 = winners_all(Xs, proto1)
    quantization_error = sum(dists1) / n
    topo_bad = 0
    for rec in 1:n
        b1, b2 = best_and_second(Xs, proto1, rec)
        dr = abs(div(b1, 5) - div(b2, 5))
        dc = abs(rem(b1, 5) - rem(b2, 5))
        if !(max(dr, dc) == 1)  # neighbours if Chebyshev ==1 (distinct)
            topo_bad += 1
        end
    end
    topographic_error = topo_bad / n
    empty_nodes = 0
    for node in 0:24
        if !any(wins1 .== node)
            empty_nodes += 1
        end
    end

    # Part 2
    sorted_children = sort(unique(children))
    fold_of = Dict{String, Int}()
    for (idx, name) in enumerate(sorted_children)
        fold_of[name] = (idx - 1) % 9  # i from 0
    end
    right_by_node = 0
    right_by_group = 0
    for fold in 0:8
        train_idx = Int[]
        test_idx = Int[]
        for rec in 1:n
            if fold_of[children[rec]] == fold
                push!(test_idx, rec)
            else
                push!(train_idx, rec)
            end
        end
        Xtrain = Xs[train_idx, :]
        Ttrain = tasks[train_idx]
        proto = train_som(Xtrain)
        wins_train, _ = winners_all(Xtrain, proto)
        node_task = majority_task(wins_train, Ttrain)
        # group clustering
        groups = cluster_groups(proto)
        # map node -> group index
        node_to_group = zeros(Int, 25)
        for gi in 1:length(groups)
            for node in groups[gi]
                node_to_group[node+1] = gi
            end
        end
        # group majority
        group_task = zeros(Int, length(groups))
        for gi in 1:length(groups)
            counts = zeros(Int, 8)
            for rec in 1:length(wins_train)
                if node_to_group[wins_train[rec]+1] == gi
                    counts[Ttrain[rec]] += 1
                end
            end
            if sum(counts) == 0
                group_task[gi] = 0
            else
                bt = 1; bc = counts[1]
                for tk in 2:7
                    if counts[tk] > bc
                        bc = counts[tk]; bt = tk
                    end
                end
                group_task[gi] = bt
            end
        end
        # test
        for rec in test_idx
            w, _ = winner_and_dist(Xs, proto, rec)
            if node_task[w+1] != 0 && node_task[w+1] == tasks[rec]
                right_by_node += 1
            end
            gi = node_to_group[w+1]
            if group_task[gi] != 0 && group_task[gi] == tasks[rec]
                right_by_group += 1
            end
        end
    end

    # write results.json with full precision
    open("results.json", "w") do io
        write(io, "{\n")
        write(io, "  \"quantization_error\": $(repr(quantization_error)),\n")
        write(io, "  \"topographic_error\": $(repr(topographic_error)),\n")
        write(io, "  \"empty_nodes\": $empty_nodes,\n")
        write(io, "  \"right_by_node\": $right_by_node,\n")
        write(io, "  \"right_by_group\": $right_by_group\n")
        write(io, "}\n")
    end
    println("quantization_error=$quantization_error topographic_error=$topographic_error empty_nodes=$empty_nodes right_by_node=$right_by_node right_by_group=$right_by_group")
end

main()

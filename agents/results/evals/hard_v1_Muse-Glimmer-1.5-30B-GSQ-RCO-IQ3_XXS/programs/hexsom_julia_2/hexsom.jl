using Printf

# ---------- helpers ----------

function parse_states(path::String)
    lines = readlines(path)
    nrow = length(lines) - 1
    ncol = 5
    X = Array{Float64}(undef, nrow, ncol)
    for i in 1:nrow
        parts = split(lines[i + 1], ',')
        for j in 1:ncol
            X[i, j] = parse(Float64, parts[j])
        end
    end
    return X
end

function parse_start_nodes(path::String)
    lines = readlines(path)
    starts = Vector{Int}(undef, length(lines) - 1)
    for i in 1:length(starts)
        starts[i] = parse(Int, strip(lines[i + 1]))
    end
    return starts
end

function zscore(X::Array{Float64,2})
    n = size(X, 1)
    Z = Array{Float64}(undef, n, 5)
    for j in 1:5
        mean = 0.0
        for i in 1:n
            mean += X[i, j]
        end
        mean /= n
        var = 0.0
        for i in 1:n
            d = X[i, j] - mean
            var += d * d
        end
        sd = sqrt(var / n)
        for i in 1:n
            Z[i, j] = (X[i, j] - mean) / sd
        end
    end
    return Z
end

function node_coords(k::Int)
    r = div(k, 12)
    c = k % 12
    x = c + 0.5 * (r % 2)
    y = r * sqrt(3.0) / 2.0
    return (x, y)
end

function torus_distance(x1::Float64, y1::Float64, x2::Float64, y2::Float64)
    Lx = 12.0
    Ly = 10.0 * sqrt(3.0) / 2.0
    best = Inf
    for m in -2:2
        dx = x1 - x2 + m * Lx
        for n in -2:2
            dy = y1 - y2 + n * Ly
            d = sqrt(dx * dx + dy * dy)
            if d < best
                best = d
            end
        end
    end
    return best
end

function build_dist_matrix()
    coords = [(node_coords(k)[1], node_coords(k)[2]) for k in 0:119]
    D = Array{Float64}(undef, 120, 120)
    for a in 1:120
        for b in 1:120
            D[a, b] = torus_distance(coords[a][1], coords[a][2], coords[b][1], coords[b][2])
        end
    end
    return D
end

function build_neighbours(D::Array{Float64,2})
    neigh = Vector{Vector{Int}}(undef, 120)
    for a in 1:120
        lst = Int[]
        for b in 1:120
            if abs(D[a, b] - 1.0) < 1e-9
                push!(lst, b)
            end
        end
        neigh[a] = lst
    end
    return neigh
end

function find_bmu(Z::Array{Float64,2}, W::Array{Float64,2})
    # W is 120 x 5, indexed by node+1
    bmu = Vector{Int}(undef, size(Z, 1))
    for i in 1:size(Z, 1)
        best_node = 1
        best_d = Inf
        for k in 1:120
            d2 = 0.0
            for j in 1:5
                diff = Z[i, j] - W[k, j]
                d2 += diff * diff
            end
            d = sqrt(d2)
            if d < best_d
                best_d = d
                best_node = k
            end
        end
        bmu[i] = best_node
    end
    return bmu
end

function find_bmu_second(Z::Array{Float64,2}, W::Array{Float64,2})
    n = size(Z, 1)
    best = Vector{Int}(undef, n)
    second = Vector{Int}(undef, n)
    best_dist = Vector{Float64}(undef, n)
    for i in 1:n
        # collect distances, then sort by (dist, node)
        dists = Vector{Float64}(undef, 120)
        for k in 1:120
            d2 = 0.0
            for j in 1:5
                diff = Z[i, j] - W[k, j]
                d2 += diff * diff
            end
            dists[k] = sqrt(d2)
        end
        order = sortperm(collect(1:120), by = k -> (dists[k], k))
        best[i] = order[1]
        second[i] = order[2]
        best_dist[i] = dists[order[1]]
    end
    return best, second, best_dist
end

function group_mean(W::Array{Float64,2}, nodes::Vector{Int})
    m = Array{Float64}(undef, 5)
    for j in 1:5
        s = 0.0
        for idx in nodes
            s += W[idx, j]
        end
        m[j] = s / length(nodes)
    end
    return m
end

function main()
    X = parse_states("states.csv")
    starts = parse_start_nodes("start_nodes.csv")
    Z = zscore(X)
    nrow = size(Z, 1)

    Dmat = build_dist_matrix()
    neigh = build_neighbours(Dmat)
    # sanity: every node has 6 neighbours
    for a in 1:120
        if length(neigh[a]) != 6
            error("node $(a-1) has $(length(neigh[a])) neighbours")
        end
    end

    W = Array{Float64}(undef, 120, 5)
    for k in 1:120
        row_idx = starts[k] + 1  # 0-based -> 1-based
        for j in 1:5
            W[k, j] = Z[row_idx, j]
        end
    end

    # Train 60 rounds
    for t in 0:59
        sigma = 4.0 * (0.5 / 4.0)^(t / 59)
        bmu = find_bmu(Z, W)
        # Aggregate sums per BMU
        counts = zeros(Int, 120)
        sums = zeros(Float64, 120, 5)
        for i in 1:nrow
            b = bmu[i]
            counts[b] += 1
            for j in 1:5
                sums[b, j] += Z[i, j]
            end
        end
        Wnew = Array{Float64}(undef, 120, 5)
        for k in 1:120
            denom = 0.0
            numer = zeros(Float64, 5)
            for b in 1:120
                if counts[b] == 0
                    continue
                end
                h = exp(-(Dmat[k, b]^2) / (2.0 * sigma^2))
                denom += h * counts[b]
                for j in 1:5
                    numer[j] += h * sums[b, j]
                end
            end
            for j in 1:5
                Wnew[k, j] = numer[j] / denom
            end
        end
        W = Wnew
    end

    best, second, best_dist = find_bmu_second(Z, W)
    qe = sum(best_dist) / nrow
    te_count = 0
    for i in 1:nrow
        if !(second[i] in neigh[best[i]])
            te_count += 1
        end
    end
    te = te_count / nrow
    nodes_used = length(Set(best))

    u = Vector{Float64}(undef, 120)
    for k in 1:120
        s = 0.0
        for nb in neigh[k]
            d2 = 0.0
            for j in 1:5
                diff = W[k, j] - W[nb, j]
                d2 += diff * diff
            end
            s += sqrt(d2)
        end
        u[k] = s / 6.0
    end

    # Agglomerative clustering to 6 groups
    groups = [Vector{Int}([k]) for k in 1:120]
    last_cost = 0.0
    while length(groups) > 6
        means = [group_mean(W, g) for g in groups]
        # order groups by smallest node for deterministic tie-breaking
        # groups already maintained? sort indices by min node
        order_g = sortperm(collect(1:length(groups)), by = idx -> minimum(groups[idx]))
        # We will iterate pairs in this order
        best_cost = Inf
        best_pair = (-1, -1)  # positions in `order_g`
        for pi in 1:length(order_g)
            for pj in (pi + 1):length(order_g)
                gi = order_g[pi]
                gj = order_g[pj]
                # touching?
                touching = false
                for a in groups[gi]
                    for b in groups[gj]
                        if b in neigh[a]
                            touching = true
                            break
                        end
                    end
                    if touching
                        break
                    end
                end
                if !touching
                    continue
                end
                A = length(groups[gi])
                B = length(groups[gj])
                d2 = 0.0
                for j in 1:5
                    diff = means[gi][j] - means[gj][j]
                    d2 += diff * diff
                end
                cost = (A * B / (A + B)) * d2
                if cost < best_cost
                    best_cost = cost
                    best_pair = (gi, gj)
                end
            end
        end
        if best_pair == (-1, -1)
            error("no touching pair")
        end
        last_cost = best_cost
        gi, gj = best_pair
        merged = vcat(groups[gi], groups[gj])
        # remove gj then gi (higher index first)
        deleteat!(groups, max(gi, gj))
        deleteat!(groups, min(gi, gj))
        push!(groups, merged)
    end

    # Number groups by smallest node
    order_g = sortperm(collect(1:length(groups)), by = idx -> minimum(groups[idx]))
    group_of = Vector{Int}(undef, 120)
    for new_id in 1:6
        idx = order_g[new_id]
        for node_idx in groups[idx]
            group_of[node_idx] = new_id - 1
        end
    end

    # Write nodes.csv
    open("nodes.csv", "w") do io
        println(io, "node,w1,w2,w3,w4,w5,u,group")
        for k in 1:120
            @printf(io, "%d,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%d\n", k - 1, W[k, 1], W[k, 2], W[k, 3], W[k, 4], W[k, 5], u[k], group_of[k])
        end
    end

    open("rows.csv", "w") do io
        println(io, "row,node")
        for i in 1:nrow
            println(io, "$(i-1),$(best[i]-1)")
        end
    end

    open("results.json", "w") do io
        @printf(io, "{\"qe\": %.15g, \"te\": %.15g, \"nodes_used\": %d, \"last_cost\": %.15g}\n", qe, te, nodes_used, last_cost)
    end
end

main()

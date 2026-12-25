using Printf

# ---------- parsing ----------
function read_states(path)
    lines = readlines(path)
    # header lines[1]
    n = length(lines) - 1
    d = 5
    # data[d, i] : column-major storage, index explicitly
    data = zeros(Float64, d, n)
    for i in 1:n
        parts = split(lines[i+1], ',')
        for dim in 1:d
            data[dim, i] = parse(Float64, parts[dim])
        end
    end
    return data
end

function read_start_nodes(path)
    lines = readlines(path)
    starts = Vector{Int}(undef, length(lines) - 1)
    for i in 1:(length(lines) - 1)
        starts[i] = parse(Int, strip(lines[i+1]))
    end
    return starts
end

# ---------- z-score ----------
function zscore(data)
    d, n = size(data)
    out = zeros(Float64, d, n)
    for dim in 1:d
        s = 0.0
        for i in 1:n
            s += data[dim, i]
        end
        mean = s / n
        var = 0.0
        for i in 1:n
            diff = data[dim, i] - mean
            var += diff * diff
        end
        sd = sqrt(var / n)
        for i in 1:n
            out[dim, i] = (data[dim, i] - mean) / sd
        end
    end
    return out
end

# ---------- geometry ----------
function node_positions()
    rows = 10
    cols = 12
    xs = zeros(Float64, rows * cols)
    ys = zeros(Float64, rows * cols)
    for k in 0:(rows * cols - 1)
        r = div(k, cols)
        c = k % cols
        xs[k+1] = c + 0.5 * (r % 2)
        ys[k+1] = r * sqrt(3.0) / 2.0
    end
    return xs, ys
end

function toroidal_distance(x1, y1, x2, y2, period_x, period_y)
    best = Inf
    for m in -2:2
        dx = x1 - x2 + m * period_x
        for n in -2:2
            dy = y1 - y2 + n * period_y
            dist = sqrt(dx * dx + dy * dy)
            if dist < best
                best = dist
            end
        end
    end
    return best
end

function distance_matrix(xs, ys)
    n = length(xs)
    period_x = 12.0
    period_y = 10.0 * sqrt(3.0) / 2.0
    D = zeros(Float64, n, n)  # D[k, b] distance between k and b (1-based)
    for k in 1:n
        for b in 1:n
            D[k, b] = toroidal_distance(xs[k], ys[k], xs[b], ys[b], period_x, period_y)
        end
    end
    return D
end

function neighbour_matrix(D)
    n = size(D, 1)
    neigh = falses(n, n)
    for k in 1:n
        for b in 1:n
            if k != b && abs(D[k, b] - 1.0) < 1e-9
                neigh[k, b] = true
            end
        end
    end
    return neigh
end

# ---------- distances in weight space ----------
function euclidean_dist(a, b)
    # a,b are vectors length 5
    s = 0.0
    for d in 1:length(a)
        diff = a[d] - b[d]
        s += diff * diff
    end
    return sqrt(s)
end

function find_bmu(x, W)
    # x length 5, W[d, k]
    best_node = 1
    best_dist = Inf
    for k in 1:size(W, 2)
        s = 0.0
        for d in 1:5
            diff = x[d] - W[d, k]
            s += diff * diff
        end
        dist = sqrt(s)
        if dist < best_dist
            best_dist = dist
            best_node = k
        end
    end
    return best_node, best_dist
end

function find_bmu_and_second(x, W)
    n = size(W, 2)
    dists = Vector{Float64}(undef, n)
    for k in 1:n
        s = 0.0
        for d in 1:5
            diff = x[d] - W[d, k]
            s += diff * diff
        end
        dists[k] = sqrt(s)
    end
    order = sortperm(collect(1:n), by = k -> (dists[k], k))
    return order[1], order[2], dists[order[1]]
end

# ---------- training ----------
function train(data, W, D, rounds)
    n_nodes = size(W, 2)
    n_data = size(data, 2)
    bmu = Vector{Int}(undef, n_data)
    # temporary new weights
    newW = zeros(Float64, 5, n_nodes)
    for t in 0:(rounds - 1)
        sigma = 4.0 * (0.5 / 4.0)^(t / 59.0)
        # BMUs for this round
        for i in 1:n_data
            x = [data[1, i], data[2, i], data[3, i], data[4, i], data[5, i]]
            b, _ = find_bmu(x, W)
            bmu[i] = b
        end
        # neighbourhood values h[k, b] for all k,b
        hmat = zeros(Float64, n_nodes, n_nodes)
        denom_factor = 2.0 * sigma * sigma
        for k in 1:n_nodes
            for b in 1:n_nodes
                d = D[k, b]
                hmat[k, b] = exp(-(d * d) / denom_factor)
            end
        end
        # simultaneous update, sum over rows in order i=1..n_data
        for k in 1:n_nodes
            num = zeros(Float64, 5)
            den = 0.0
            for i in 1:n_data
                h = hmat[k, bmu[i]]
                den += h
                for dim in 1:5
                    num[dim] += h * data[dim, i]
                end
            end
            for dim in 1:5
                newW[dim, k] = num[dim] / den
            end
        end
        # copy newW into W
        for k in 1:n_nodes
            for dim in 1:5
                W[dim, k] = newW[dim, k]
            end
        end
    end
    return W
end

# ---------- clustering ----------
function group_mean(W, nodes)
    mean = zeros(Float64, 5)
    for node in nodes
        for d in 1:5
            mean[d] += W[d, node]
        end
    end
    for d in 1:5
        mean[d] /= length(nodes)
    end
    return mean
end

function touches(neigh, group_a, group_b)
    for a in group_a
        for b in group_b
            if neigh[a, b]
                return true
            end
        end
    end
    return false
end

function cluster_groups(W, neigh)
    groups = [Vector{Int}([k]) for k in 1:120]
    last_cost = 0.0
    while length(groups) > 6
        best_cost = Inf
        best_i = -1
        best_j = -1
        for i in 1:(length(groups) - 1)
            for j in (i+1):length(groups)
                if !touches(neigh, groups[i], groups[j])
                    continue
                end
                A = length(groups[i])
                B = length(groups[j])
                ma = group_mean(W, groups[i])
                mb = group_mean(W, groups[j])
                sq = 0.0
                for d in 1:5
                    diff = ma[d] - mb[d]
                    sq += diff * diff
                end
                cost = A * B / (A + B) * sq
                if cost < best_cost
                    best_cost = cost
                    best_i = i
                    best_j = j
                end
            end
        end
        # merge best_j into best_i, keep groups sorted by node
        merged = vcat(groups[best_i], groups[best_j])
        sort!(merged)
        groups[best_i] = merged
        deleteat!(groups, best_j)
        last_cost = best_cost
    end
    # number groups by smallest node ascending
    # sort groups by minimum node
    sort!(groups, by = g -> minimum(g))
    group_of = zeros(Int, 120)
    for gi in 1:6
        for node in groups[gi]
            group_of[node] = gi - 1
        end
    end
    return group_of, last_cost
end

function main()
    data_raw = read_states("states.csv")
    data = zscore(data_raw)
    starts = read_start_nodes("start_nodes.csv")
    xs, ys = node_positions()
    D = distance_matrix(xs, ys)
    neigh = neighbour_matrix(D)

    # initial weights W[d, k] from start row (0-based row -> data column row+1)
    W = zeros(Float64, 5, 120)
    for k in 0:119
        row0 = starts[k+1]
        for d in 1:5
            W[d, k+1] = data[d, row0+1]
        end
    end

    W = train(data, W, D, 60)

    # final evaluation
    best_nodes = Vector{Int}(undef, 1500)
    second_nodes = Vector{Int}(undef, 1500)
    qe_sum = 0.0
    te_count = 0
    for i in 1:1500
        x = [data[1, i], data[2, i], data[3, i], data[4, i], data[5, i]]
        b, s, dist = find_bmu_and_second(x, W)
        best_nodes[i] = b
        second_nodes[i] = s
        qe_sum += dist
        if !neigh[b, s]
            te_count += 1
        end
    end
    qe = qe_sum / 1500
    te = te_count / 1500
    nodes_used = length(Set(best_nodes))

    # u per node
    u_vals = zeros(Float64, 120)
    for k in 1:120
        sumd = 0.0
        cnt = 0
        for nb in 1:120
            if neigh[k, nb]
                wk = [W[1, k], W[2, k], W[3, k], W[4, k], W[5, k]]
                wn = [W[1, nb], W[2, nb], W[3, nb], W[4, nb], W[5, nb]]
                sumd += euclidean_dist(wk, wn)
                cnt += 1
            end
        end
        u_vals[k] = sumd / cnt
    end

    group_of, last_cost = cluster_groups(W, neigh)

    # write nodes.csv
    open("nodes.csv", "w") do io
        println(io, "node,w1,w2,w3,w4,w5,u,group")
        for k in 1:120
            write(io, "$(k-1),")
            for d in 1:5
                print(io, @sprintf("%.15g", W[d, k]))
                print(io, d < 5 ? "," : ",")
            end
            print(io, @sprintf("%.15g", u_vals[k]))
            print(io, ",$(group_of[k])")
            println(io)
        end
    end

    open("rows.csv", "w") do io
        println(io, "row,node")
        for i in 1:1500
            println(io, "$(i-1),$(best_nodes[i]-1)")
        end
    end

    open("results.json", "w") do io
        print(io, "{\"qe\": ")
        print(io, @sprintf("%.15g", qe))
        print(io, ", \"te\": ")
        print(io, @sprintf("%.15g", te))
        print(io, ", \"nodes_used\": $(nodes_used), \"last_cost\": ")
        print(io, @sprintf("%.15g", last_cost))
        println(io, "}")
    end
end

main()

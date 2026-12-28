using Printf

function load_data(path)
    lines = readlines(path)
    data = Matrix{Float64}(undef, 600, 64)
    for i in 1:600
        parts = split(lines[i+1], ',')
        for j in 1:64
            data[i, j] = parse(Float64, parts[j])
        end
    end
    return data
end

# winners and squared distances (direct, tie -> smaller node index)
function winners_dist2(data, nodes)
    P = size(data, 1); N = size(nodes, 1); D = size(data, 2)
    winners = Vector{Int}(undef, P)
    d2s = Vector{Float64}(undef, P)
    for p in 1:P
        best = Inf; bestidx = 1
        for idx in 1:N
            acc = 0.0
            @simd for j in 1:D
                diff = data[p, j] - nodes[idx, j]
                acc += diff * diff
            end
            if acc < best
                best = acc; bestidx = idx
            end
        end
        winners[p] = bestidx
        d2s[p] = best
    end
    return winners, d2s
end

function train_stage(data, nodes, n, R, a, b)
    N = n * n; D = size(data, 2); P = size(data, 1)
    # grid squared distances between nodes (node idx -> row, col 0-based)
    rows = Vector{Int}(undef, N); cols = Vector{Int}(undef, N)
    for idx in 1:N
        rows[idx] = div(idx - 1, n)
        cols[idx] = rem(idx - 1, n)
    end
    grid_d2 = Matrix{Float64}(undef, N, N)
    for i in 1:N, k in 1:N
        dr = rows[i] - rows[k]; dc = cols[i] - cols[k]
        grid_d2[i, k] = Float64(dr * dr + dc * dc)
    end
    for t in 0:(R-1)
        s = a + (b - a) * t / (R - 1)
        w, _ = winners_dist2(data, nodes)
        # aggregate pictures by winner
        sums = zeros(Float64, N, D)
        counts = zeros(Float64, N)
        for p in 1:P
            k = w[p]
            counts[k] += 1.0
            for j in 1:D
                sums[k, j] += data[p, j]
            end
        end
        weights = exp.(-grid_d2 ./ (2.0 * s * s))
        denom = weights * counts  # N vector
        numer = weights * sums     # N x D
        # guard against zero denom (should not happen; s>0, weights>0 for close nodes)
        for i in 1:N
            if denom[i] != 0.0
                for j in 1:D
                    nodes[i, j] = numer[i, j] / denom[i]
                end
            end
        end
    end
    return nodes
end

function initial_nodes(data, N)
    nodes = Matrix{Float64}(undef, N, 64)
    for i in 0:(N-1)
        pic = div(i * 600, N) + 1  # 0-based floor(i*600/N), +1 for Julia
        for j in 1:64
            nodes[i+1, j] = data[pic, j]
        end
    end
    return nodes
end

function expand(nodes, old_n, new_n)
    # new_n = 2*old_n assumed
    out = Matrix{Float64}(undef, new_n * new_n, 64)
    for r in 0:(new_n-1), c in 0:(new_n-1)
        old_idx = old_n * div(r, 2) + div(c, 2) + 1
        new_idx = new_n * r + c + 1
        for j in 1:64
            out[new_idx, j] = nodes[old_idx, j]
        end
    end
    return out
end

function evaluate(data, nodes)
    w, d2s = winners_dist2(data, nodes)
    err = sum(sqrt.(d2s)) / length(d2s)
    present = Set(w)
    empty = size(nodes, 1) - length(present)
    return err, empty
end

function main()
    data = load_data("digits.csv")

    # normal
    nodes_n = initial_nodes(data, 256)
    train_stage(data, nodes_n, 16, 40, 8.0, 0.5)
    en, empn = evaluate(data, nodes_n)
    work_normal = 40 * 600 * 256

    # growing
    nodes_g = initial_nodes(data, 16)
    train_stage(data, nodes_g, 4, 10, 2.0, 0.5)
    nodes_g = expand(nodes_g, 4, 8)
    train_stage(data, nodes_g, 8, 10, 2.0, 0.5)
    nodes_g = expand(nodes_g, 8, 16)
    train_stage(data, nodes_g, 16, 10, 2.0, 0.5)
    eg, empg = evaluate(data, nodes_g)
    work_growing = 10*600*16 + 10*600*64 + 10*600*256

    # rival
    nodes_r = initial_nodes(data, 256)
    train_stage(data, nodes_r, 16, 13, 8.0, 0.5)
    er, empr = evaluate(data, nodes_r)
    work_rival = 13 * 600 * 256

    function fmt(x)
        return @sprintf("%.17g", x)
    end
    open("results.json", "w") do io
        write(io, "{\n")
        write(io, "  \"work_normal\": $(work_normal),\n")
        write(io, "  \"work_growing\": $(work_growing),\n")
        write(io, "  \"work_rival\": $(work_rival),\n")
        write(io, "  \"error_normal\": $(fmt(en)),\n")
        write(io, "  \"error_growing\": $(fmt(eg)),\n")
        write(io, "  \"error_rival\": $(fmt(er)),\n")
        write(io, "  \"empty_normal\": $(empn),\n")
        write(io, "  \"empty_growing\": $(empg),\n")
        write(io, "  \"empty_rival\": $(empr)\n")
        write(io, "}\n")
    end
    println("normal err=$en empty=$empn")
    println("growing err=$eg empty=$empg")
    println("rival err=$er empty=$empr")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

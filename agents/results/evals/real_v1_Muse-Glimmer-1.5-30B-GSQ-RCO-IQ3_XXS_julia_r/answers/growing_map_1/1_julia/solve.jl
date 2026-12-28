using LinearAlgebra, Printf, Statistics

function load_data(path)
    lines = readlines(path)
    X = zeros(Float64, 600, 64)
    for i in 1:600
        parts = split(lines[i+1], ',')
        for j in 1:64
            X[i, j] = parse(Float64, parts[j])
        end
    end
    return X
end

function init_nodes(X, n)
    N = n * n
    nodes = zeros(Float64, N, 64)
    for i in 0:N-1
        idx = floor(Int, i * 600 / N) + 1  # 0-based picture -> 1-based Julia
        nodes[i+1, :] .= X[idx, :]
    end
    return nodes
end

function grow_nodes(nodes_old, n_old, n_new)
    # n_new = 2*n_old
    nodes = zeros(Float64, n_new*n_new, 64)
    for r in 0:n_new-1
        for c in 0:n_new-1
            old_idx = n_old * div(r, 2) + div(c, 2) + 1
            new_idx = n_new * r + c + 1
            nodes[new_idx, :] .= nodes_old[old_idx, :]
        end
    end
    return nodes
end

function grid_dist2(n)
    N = n * n
    D = zeros(Float64, N, N)
    for a in 0:N-1
        ra, ca = div(a, n), rem(a, n)
        for b in 0:N-1
            rb, cb = div(b, n), rem(b, n)
            D[a+1, b+1] = Float64((ra - rb)^2 + (ca - cb)^2)
        end
    end
    return D
end

# Winners: 1-based node index per picture, smallest Euclidean distance,
# tie -> smaller node number (first occurrence with strict improvement).
# Direct computation (not dot-product formula) so identical nodes give
# exactly identical distances and the tie rule is honoured.
function winners(X, nodes)
    w = Vector{Int}(undef, size(X, 1))
    for i in 1:size(X, 1)
        best = Inf
        bi = 1
        for j in 1:size(nodes, 1)
            d2 = 0.0
            @inbounds for k in 1:64
                diff = X[i, k] - nodes[j, k]
                d2 += diff * diff
            end
            if d2 < best
                best = d2
                bi = j
            end
        end
        w[i] = bi
    end
    return w
end

function train_agg(X, nodes, n, R, a, b)
    D = grid_dist2(n)
    N = n * n
    for t in 0:R-1
        s = R == 1 ? a : a + (b - a) * t / (R - 1)
        w = winners(X, nodes)
        # aggregate per winner: counts and sums
        C = zeros(Float64, N)
        S = zeros(Float64, N, 64)
        for i in 1:size(X, 1)
            k = w[i]
            C[k] += 1.0
            S[k, :] .+= X[i, :]
        end
        W = exp.(-D ./ (2.0 * s^2))
        # numerator: W * S (per-winner sums) ; denominator: W * C
        numer = W * S
        denom = W * C
        nodes = numer ./ denom
    end
    return nodes
end

function train_naive(X, nodes, n, R, a, b)
    D = grid_dist2(n)
    N = n * n
    for t in 0:R-1
        s = R == 1 ? a : a + (b - a) * t / (R - 1)
        w = winners(X, nodes)
        new_nodes = zeros(Float64, N, 64)
        for j in 1:N
            num = zeros(Float64, 64)
            den = 0.0
            for i in 1:size(X, 1)
                wt = exp(-D[j, w[i]] / (2.0 * s^2))
                num .+= wt .* X[i, :]
                den += wt
            end
            new_nodes[j, :] .= num ./ den
        end
        nodes = new_nodes
    end
    return nodes
end

function final_stats(X, nodes)
    w = winners(X, nodes)
    errs = zeros(Float64, size(X, 1))
    for i in 1:size(X, 1)
        errs[i] = sqrt(sum((X[i, :] .- nodes[w[i], :]) .^ 2))
    end
    empty = count(k -> !any(==(k), w), 1:size(nodes, 1))
    return mean(errs), empty
end

function main()
    X = load_data("digits.csv")

    # Normal 16x16, 40 rounds, 8 -> 0.5
    nodes_normal = train_agg(X, init_nodes(X, 16), 16, 40, 8.0, 0.5)
    err_normal, empty_normal = final_stats(X, nodes_normal)

    # Rival: 13 rounds, 8 -> 0.5
    nodes_rival = train_agg(X, init_nodes(X, 16), 16, 13, 8.0, 0.5)
    err_rival, empty_rival = final_stats(X, nodes_rival)

    # Growing
    nodes_g = train_agg(X, init_nodes(X, 4), 4, 10, 2.0, 0.5)
    nodes_g = train_agg(X, grow_nodes(nodes_g, 4, 8), 8, 10, 2.0, 0.5)
    nodes_g = train_agg(X, grow_nodes(nodes_g, 8, 16), 16, 10, 2.0, 0.5)
    err_growing, empty_growing = final_stats(X, nodes_g)

    work_normal = 40 * 600 * 256
    work_growing = 10*600*16 + 10*600*64 + 10*600*256
    work_rival = 13 * 600 * 256

    json = string(
        "{\"work_normal\": ", work_normal,
        ", \"work_growing\": ", work_growing,
        ", \"work_rival\": ", work_rival,
        ", \"error_normal\": ", repr(err_normal),
        ", \"error_growing\": ", repr(err_growing),
        ", \"error_rival\": ", repr(err_rival),
        ", \"empty_normal\": ", empty_normal,
        ", \"empty_growing\": ", empty_growing,
        ", \"empty_rival\": ", empty_rival,
        "}"
    )
    write("results.json", json)
    println(json)
end

if length(ARGS) >= 1 && ARGS[1] == "test"
    X = load_data("digits.csv")
    # Small subset comparison: use full data but small map / few rounds
    n1 = init_nodes(X, 4)
    a1 = train_agg(X, copy(n1), 4, 5, 2.0, 0.5)
    a2 = train_naive(X, copy(n1), 4, 5, 2.0, 0.5)
    println("max diff agg vs naive (4x4, 5 rounds): ", maximum(abs.(a1 .- a2)))
    # Also check growth mapping on tiny example
    old = reshape(collect(1:16), 4, 4) |> x -> Float64.(x)
    # Just check grow function shape / values by constructing explicit
    test_old = zeros(Float64, 16, 64)
    for i in 1:16
        test_old[i, :] .= Float64(i)
    end
    g = grow_nodes(test_old, 4, 8)
    println("grow shape: ", size(g), " node (r=1,c=1) value: ", g[1,1], " node (r=3,c=3) value: ", g[8*2+2+1, 1]) # r=2,c=2 -> old floor 1,1 => idx 6
    println("grow node 25 (r=3,c=0) value: ", g[25,1])
else
    main()
end

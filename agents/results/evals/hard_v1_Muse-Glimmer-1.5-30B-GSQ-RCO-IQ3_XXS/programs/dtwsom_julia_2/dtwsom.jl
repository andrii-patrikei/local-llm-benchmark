using Printf

# Data containers (column-major: first index = step, second = recording/node)
struct Recordings
    a::Matrix{Float64}   # a[step+1, recording+1]
    b::Matrix{Float64}
    n::Vector{Int}       # length per recording
    kinds::Vector{String}
end

function parse_recordings(path::String)
    lines = split(read(path, String), '\n', keepempty=false)
    # Determine max length first pass is not needed: allocate 80 x 90 (max 80 steps stated)
    a = zeros(Float64, 80, 90)
    b = zeros(Float64, 80, 90)
    n = zeros(Int, 90)
    kinds = Vector{String}(undef, 90)
    for li in 2:length(lines)
        line = strip(lines[li])
        isempty(line) && continue
        parts = split(line, ',')
        rec = parse(Int, parts[1])
        kind = strip(parts[2])
        step = parse(Int, parts[3])
        val_a = parse(Float64, parts[4])
        val_b = parse(Float64, parts[5])
        kinds[rec + 1] = kind
        a[step + 1, rec + 1] = val_a
        b[step + 1, rec + 1] = val_b
        n[rec + 1] = step + 1  # steps are 0..n-1, in order
    end
    return Recordings(a, b, n, kinds)
end

function parse_int_list(path::String)
    lines = split(read(path, String), '\n', keepempty=false)
    out = Int[]
    for li in 2:length(lines)
        line = strip(lines[li])
        isempty(line) && continue
        push!(out, parse(Int, line))
    end
    return out
end

# Initial weights: node k starts with recording start[k], stretched to 48 steps.
function initial_weights(rec::Recordings, start::Vector{Int})
    W_a = zeros(Float64, 48, 20)
    W_b = zeros(Float64, 48, 20)
    for k in 0:19
        rec_id = start[k + 1]
        nn = rec.n[rec_id + 1]
        for i in 0:47
            p = i * (nn - 1) / 47.0
            idx = floor(Int, p)  # 0-based index of first neighbour
            if idx >= nn - 1
                W_a[i + 1, k + 1] = rec.a[nn, rec_id + 1]
                W_b[i + 1, k + 1] = rec.b[nn, rec_id + 1]
            else
                frac = p - idx
                W_a[i + 1, k + 1] = rec.a[idx + 1, rec_id + 1] * (1.0 - frac) +
                                     rec.a[idx + 2, rec_id + 1] * frac
                W_b[i + 1, k + 1] = rec.b[idx + 1, rec_id + 1] * (1.0 - frac) +
                                     rec.b[idx + 2, rec_id + 1] * frac
            end
        end
    end
    return W_a, W_b
end

# Band test (integer arithmetic): 5*|i*(n-1) - j*47| <= 47*(n-1)
@inline function allowed(i::Int, j::Int, n::Int)
    return 5 * abs(i * (n - 1) - j * 47) <= 47 * (n - 1)
end

# Compute DTW distance between node column k and recording rec_id.
# If learn=true, also accumulate, for each step i, the sum/count of x[j]
# over all path cells (i,j). Uses scratch S (48 x 80).
function dtw(W_a::Matrix{Float64}, W_b::Matrix{Float64}, k::Int,
             rec::Recordings, rec_id::Int, S::Matrix{Float64},
             learn::Bool, sum_a::Matrix{Float64}, sum_b::Matrix{Float64},
             cnt::Matrix{Int})
    nn = rec.n[rec_id + 1]
    nm1 = nn - 1
    # Fill S with Inf first for the used part
    for j in 1:nn
        for i in 1:48
            S[i, j] = Inf
        end
    end
    for i in 0:47
        for j in 0:nm1
            if !allowed(i, j, nn)
                continue
            end
            da = W_a[i + 1, k + 1] - rec.a[j + 1, rec_id + 1]
            db = W_b[i + 1, k + 1] - rec.b[j + 1, rec_id + 1]
            cost = da * da + db * db
            if i == 0 && j == 0
                S[i + 1, j + 1] = cost
            else
                best = Inf
                if i > 0 && j > 0
                    best = S[i, j]  # S(i-1, j-1)
                end
                if i > 0
                    v = S[i, j + 1]  # S(i-1, j)
                    if v < best
                        best = v
                    end
                end
                if j > 0
                    v = S[i + 1, j]  # S(i, j-1)
                    if v < best
                        best = v
                    end
                end
                S[i + 1, j + 1] = cost + best
            end
        end
    end
    dist = sqrt(S[48, nn])

    if learn
        # Reset accumulators for this node (column k+1)
        for i in 1:48
            sum_a[i, k + 1] = 0.0
            sum_b[i, k + 1] = 0.0
            cnt[i, k + 1] = 0
        end
        i = 47
        j = nm1
        while true
            sum_a[i + 1, k + 1] += rec.a[j + 1, rec_id + 1]
            sum_b[i + 1, k + 1] += rec.b[j + 1, rec_id + 1]
            cnt[i + 1, k + 1] += 1
            if i == 0 && j == 0
                break
            end
            # Choose predecessor with smallest S; tie priority:
            # (i-1,j-1) before (i-1,j) before (i,j-1)
            chosen = nothing
            best = Inf
            if i > 0 && j > 0
                v = S[i, j]
                if allowed(i - 1, j - 1, nn) && v < best
                    best = v
                    chosen = (i - 1, j - 1)
                end
            end
            if i > 0
                v = S[i, j + 1]
                if allowed(i - 1, j, nn) && v < best
                    best = v
                    chosen = (i - 1, j)
                end
            end
            if j > 0
                v = S[i + 1, j]
                if allowed(i, j - 1, nn) && v < best
                    best = v
                    chosen = (i, j - 1)
                end
            end
            if chosen === nothing
                # Should not happen for a reachable cell; break to avoid loop.
                break
            end
            i, j = chosen
        end
    end
    return dist
end

function main()
    rec = parse_recordings("recordings.csv")
    start = parse_int_list("start.csv")
    order = parse_int_list("order.csv")

    W_a, W_b = initial_weights(rec, start)

    S = zeros(Float64, 48, 80)
    sum_a = zeros(Float64, 48, 20)
    sum_b = zeros(Float64, 48, 20)
    cnt = zeros(Int, 48, 20)
    dists = zeros(Float64, 20)

    # Training: 3600 steps
    for t in 0:3599
        x_id = order[t + 1]
        # Compute distances and paths for all nodes with weights before this step
        for k in 0:19
            dists[k + 1] = dtw(W_a, W_b, k, rec, x_id, S, true, sum_a, sum_b, cnt)
        end
        # Best node: smallest distance, tie -> lower number
        best = 0
        best_d = dists[1]
        for k in 1:19
            if dists[k + 1] < best_d
                best_d = dists[k + 1]
                best = k
            end
        end
        u = t / 3599.0
        alpha = 0.5 * (0.02 / 0.5)^u
        sigma = 2.5 * (0.4 / 2.5)^u
        brow = div(best, 5)
        bcol = rem(best, 5)
        for k in 0:19
            d2 = (div(k, 5) - brow)^2 + (rem(k, 5) - bcol)^2
            h = exp(-d2 / (2.0 * sigma * sigma))
            factor = alpha * h
            for i in 1:48
                c = cnt[i, k + 1]
                m_a = sum_a[i, k + 1] / c
                m_b = sum_b[i, k + 1] / c
                W_a[i, k + 1] += factor * (m_a - W_a[i, k + 1])
                W_b[i, k + 1] += factor * (m_b - W_b[i, k + 1])
            end
        end
    end

    # Final evaluation
    best_nodes = Vector{Int}(undef, 90)
    best_dists = Vector{Float64}(undef, 90)
    second_nodes = Vector{Int}(undef, 90)
    for r in 0:89
        dvec = zeros(Float64, 20)
        for k in 0:19
            dvec[k + 1] = dtw(W_a, W_b, k, rec, r, S, false, sum_a, sum_b, cnt)
        end
        # best and second best: smallest distances, tie -> lower number
        best = 0
        for k in 1:19
            if dvec[k + 1] < dvec[best + 1]
                best = k
            end
        end
        second = -1
        for k in 0:19
            if k == best
                continue
            end
            if second == -1 || dvec[k + 1] < dvec[second + 1]
                second = k
            end
        end
        best_nodes[r + 1] = best
        best_dists[r + 1] = dvec[best + 1]
        second_nodes[r + 1] = second
    end

    qe = sum(best_dists) / 90.0

    te_count = 0
    for r in 0:89
        b1 = best_nodes[r + 1]
        b2 = second_nodes[r + 1]
        dr = abs(div(b1, 5) - div(b2, 5))
        dc = abs(rem(b1, 5) - rem(b2, 5))
        is_neighbour = (dr + dc == 1)
        if !is_neighbour
            te_count += 1
        end
    end
    te = te_count / 90.0

    nodes_used = length(Set(best_nodes))

    # Purity: per node, count of most frequent kind (one kind only if tied)
    purity_num = 0
    for k in 0:19
        counts = Dict{String,Int}()
        for r in 0:89
            if best_nodes[r + 1] == k
                kind = rec.kinds[r + 1]
                counts[kind] = get(counts, kind, 0) + 1
            end
        end
        if !isempty(counts)
            purity_num += maximum(values(counts))
        end
    end
    purity = purity_num / 90.0

    # weights.csv
    open("weights.csv", "w") do io
        println(io, "node,step,a,b")
        for k in 0:19
            for i in 0:47
                @printf(io, "%d,%d,%.17g,%.17g\n", k, i, W_a[i + 1, k + 1], W_b[i + 1, k + 1])
            end
        end
    end

    # nodes.csv
    open("nodes.csv", "w") do io
        println(io, "recording,node,distance")
        for r in 0:89
            @printf(io, "%d,%d,%.17g\n", r, best_nodes[r + 1], best_dists[r + 1])
        end
    end

    # results.json
    open("results.json", "w") do io
        @printf(io, "{\"qe\": %.17g, \"te\": %.17g, \"nodes_used\": %d, \"purity\": %.17g}\n",
                qe, te, nodes_used, purity)
    end
end

main()

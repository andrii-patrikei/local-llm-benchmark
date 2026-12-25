using Printf

# Read a file whose first token is a header and whose remaining tokens are integers.
function read_int_list(filename::String)
    txt = read(filename, String)
    txt = replace(txt, ',' => '\n')
    vals = Int[]
    for tok in split(txt)
        if tok != "recording" && !isempty(tok)
            push!(vals, parse(Int, tok))
        end
    end
    return vals
end

# Recordings: rec_a[r][step] (1-based step), rec_b, kinds, lengths.
function read_recordings(filename::String)
    rec_a = Vector{Vector{Float64}}()
    rec_b = Vector{Vector{Float64}}()
    kinds = Vector{String}()
    for line in readlines(filename)
        if startswith(line, "recording,")
            continue
        end
        parts = split(line, ',')
        r = parse(Int, parts[1]) + 1          # 1-based recording index
        kind = String(parts[2])
        step = parse(Int, parts[3]) + 1       # 1-based step index
        a = parse(Float64, parts[4])
        b = parse(Float64, parts[5])
        if r > length(rec_a)
            while length(rec_a) < r
                push!(rec_a, Float64[])
                push!(rec_b, Float64[])
                push!(kinds, "")
            end
        end
        if length(rec_a[r]) < step
            while length(rec_a[r]) < step
                push!(rec_a[r], 0.0)
                push!(rec_b[r], 0.0)
            end
        end
        rec_a[r][step] = a
        rec_b[r][step] = b
        kinds[r] = kind
    end
    return rec_a, rec_b, kinds
end

# Linear interpolation of a recording to 48 steps (0-based i).
function stretch_value(xs::Vector{Float64}, i::Int)
    n = length(xs)
    if n == 1
        return xs[1]
    end
    p = i * (n - 1) / 47.0
    lo = floor(Int, p)          # 0-based step
    if lo >= n - 1
        return xs[n]
    end
    frac = p - lo
    return xs[lo + 1] + frac * (xs[lo + 2] - xs[lo + 1])
end

function allowed_cell(i::Int, j::Int, n::Int)
    return 5 * abs(i * (n - 1) - j * 47) <= 47 * (n - 1)
end

# Compute DTW distance and backtracked path for one node (weights wa/wb,
# 48 x n1-based indexing wa[step]) against one recording.
# Returns (distance, path) where path is a Vector of (i, j) 0-based cells
# in forward order from (0,0) to (47, n-1).
function dtw_distance_path(wa::Vector{Float64}, wb::Vector{Float64},
                          xa::Vector{Float64}, xb::Vector{Float64})
    n = length(xa)
    S = Array{Float64}(undef, 48, n)
    for i in 0:47
        for j in 0:(n - 1)
            if !allowed_cell(i, j, n)
                continue
            end
            da = wa[i + 1] - xa[j + 1]
            db = wb[i + 1] - xb[j + 1]
            cost = da * da + db * db
            if i == 0 && j == 0
                S[i + 1, j + 1] = cost
            else
                best = Inf
                if i > 0 && j > 0 && allowed_cell(i - 1, j - 1, n)
                    best = S[i, j]
                end
                if i > 0 && allowed_cell(i - 1, j, n)
                    v = S[i, j + 1]
                    if v < best
                        best = v
                    end
                end
                if j > 0 && allowed_cell(i, j - 1, n)
                    v = S[i + 1, j]
                    if v < best
                        best = v
                    end
                end
                S[i + 1, j + 1] = cost + best
            end
        end
    end
    dist = sqrt(S[48, n])
    # Backtrack from (47, n-1) to (0, 0), tie order:
    # (i-1, j-1) before (i-1, j) before (i, j-1).
    path_rev = Tuple{Int, Int}[]
    i = 47
    j = n - 1
    while true
        push!(path_rev, (i, j))
        if i == 0 && j == 0
            break
        end
        cand = Tuple{Int, Int}[]
        if i > 0 && j > 0 && allowed_cell(i - 1, j - 1, n)
            push!(cand, (i - 1, j - 1))
        end
        if i > 0 && allowed_cell(i - 1, j, n)
            push!(cand, (i - 1, j))
        end
        if j > 0 && allowed_cell(i, j - 1, n)
            push!(cand, (i, j - 1))
        end
        # Choose smallest S; cand is already in tie-priority order,
        # so use strict < to keep earlier candidate on ties.
        best_cell = cand[1]
        best_val = S[best_cell[1] + 1, best_cell[2] + 1]
        for c in cand[2:end]
            v = S[c[1] + 1, c[2] + 1]
            if v < best_val
                best_val = v
                best_cell = c
            end
        end
        i, j = best_cell
    end
    reverse!(path_rev)
    return dist, path_rev
end

function fmt17(x::Float64)
    return @sprintf("%.17g", x)
end

function main()
    rec_a, rec_b, kinds = read_recordings("recordings.csv")
    nrec = length(rec_a)
    start = read_int_list("start.csv")
    order = read_int_list("order.csv")

    # Weights: wa[k+1, i+1] for node k, step i. Explicit 1-based indexing
    # (Julia is column-major, but node/step axes are handled explicitly).
    wa = Array{Float64}(undef, 20, 48)
    wb = Array{Float64}(undef, 20, 48)
    for k in 0:19
        r = start[k + 1] + 1
        for i in 0:47
            wa[k + 1, i + 1] = stretch_value(rec_a[r], i)
            wb[k + 1, i + 1] = stretch_value(rec_b[r], i)
        end
    end

    # Training: 3600 steps.
    for t in 0:3599
        r = order[t + 1] + 1
        xa = rec_a[r]
        xb = rec_b[r]
        dists = Vector{Float64}(undef, 20)
        paths = Vector{Vector{Tuple{Int, Int}}}(undef, 20)
        for k in 0:19
            # Extract this node's weight vectors (copy for the DTW function).
            w_a = Vector{Float64}(undef, 48)
            w_b = Vector{Float64}(undef, 48)
            for i in 1:48
                w_a[i] = wa[k + 1, i]
                w_b[i] = wb[k + 1, i]
            end
            d, p = dtw_distance_path(w_a, w_b, xa, xb)
            dists[k + 1] = d
            paths[k + 1] = p
        end
        # Best node: smallest distance, tie -> lower number.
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
        # Update every node along its pre-step path.
        for k in 0:19
            row = div(k, 5)
            col = rem(k, 5)
            d2 = (row - brow)^2 + (col - bcol)^2
            h = exp(-d2 / (2 * sigma^2))
            if h == 0.0
                continue
            end
            sum_a = zeros(Float64, 48)
            sum_b = zeros(Float64, 48)
            cnt = zeros(Int, 48)
            for (i, j) in paths[k + 1]
                sum_a[i + 1] += xa[j + 1]
                sum_b[i + 1] += xb[j + 1]
                cnt[i + 1] += 1
            end
            coeff = alpha * h
            for i in 1:48
                if cnt[i] > 0
                    ma = sum_a[i] / cnt[i]
                    mb = sum_b[i] / cnt[i]
                    wa[k + 1, i] += coeff * (ma - wa[k + 1, i])
                    wb[k + 1, i] += coeff * (mb - wb[k + 1, i])
                end
            end
        end
    end

    # Final evaluation.
    best_nodes = Vector{Int}(undef, nrec)
    best_dists = Vector{Float64}(undef, nrec)
    second_nodes = Vector{Int}(undef, nrec)
    for r in 1:nrec
        xa = rec_a[r]
        xb = rec_b[r]
        dists = Vector{Float64}(undef, 20)
        for k in 0:19
            w_a = Vector{Float64}(undef, 48)
            w_b = Vector{Float64}(undef, 48)
            for i in 1:48
                w_a[i] = wa[k + 1, i]
                w_b[i] = wb[k + 1, i]
            end
            d, _ = dtw_distance_path(w_a, w_b, xa, xb)
            dists[k + 1] = d
        end
        best = 0
        best_d = dists[1]
        for k in 1:19
            if dists[k + 1] < best_d
                best_d = dists[k + 1]
                best = k
            end
        end
        # Second best among the remaining nodes (smallest distance, tie lower).
        second = -1
        second_d = Inf
        for k in 0:19
            if k == best
                continue
            end
            if dists[k + 1] < second_d
                second_d = dists[k + 1]
                second = k
            end
        end
        best_nodes[r] = best
        best_dists[r] = best_d
        second_nodes[r] = second
    end

    qe = sum(best_dists) / nrec
    te_count = 0
    for r in 1:nrec
        b = best_nodes[r]
        s = second_nodes[r]
        if abs(div(b, 5) - div(s, 5)) + abs(rem(b, 5) - rem(s, 5)) != 1
            te_count += 1
        end
    end
    te = te_count / nrec
    nodes_used = length(Set(best_nodes))
    # Purity: for each node, count of its most frequent kind (counted once
    # even if tied); sum over nodes divided by nrec.
    purity_num = 0
    for k in 0:19
        counts = Dict{String, Int}()
        for r in 1:nrec
            if best_nodes[r] == k
                counts[kinds[r]] = get(counts, kinds[r], 0) + 1
            end
        end
        if !isempty(counts)
            purity_num += maximum(values(counts))
        end
    end
    purity = purity_num / nrec

    # weights.csv
    open("weights.csv", "w") do io
        println(io, "node,step,a,b")
        for k in 0:19
            for i in 0:47
                println(io, string(k, ",", i, ",",
                    fmt17(wa[k + 1, i + 1]), ",",
                    fmt17(wb[k + 1, i + 1])))
            end
        end
    end
    # nodes.csv
    open("nodes.csv", "w") do io
        println(io, "recording,node,distance")
        for r in 0:(nrec - 1)
            println(io, string(r, ",", best_nodes[r + 1], ",",
                fmt17(best_dists[r + 1])))
        end
    end
    # results.json
    open("results.json", "w") do io
        println(io, string("{\"qe\": ", fmt17(qe),
            ", \"te\": ", fmt17(te),
            ", \"nodes_used\": ", nodes_used,
            ", \"purity\": ", fmt17(purity), "}"))
    end
end

main()

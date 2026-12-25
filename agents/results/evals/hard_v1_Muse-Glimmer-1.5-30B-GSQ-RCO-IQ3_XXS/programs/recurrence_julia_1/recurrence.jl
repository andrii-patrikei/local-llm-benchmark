using Printf

const NSTATE = 19950
const THRESH = 1400
const MINSEP = 118
const DIAG_MIN = 20
const VERT_MIN = 5

function read_signal(path)
    vals = Int[]
    for line in readlines(path)
        isempty(strip(line)) && continue
        if strip(line) == "value"
            continue
        end
        push!(vals, parse(Int, strip(line)))
    end
    return vals
end

function build_states(s)
    n = length(s) - 50
    x1 = Vector{Int}(undef, n)
    x2 = Vector{Int}(undef, n)
    x3 = Vector{Int}(undef, n)
    @inbounds for i in 1:n
        x1[i] = s[i]
        x2[i] = s[i + 25]
        x3[i] = s[i + 50]
    end
    return x1, x2, x3
end

# Build R column by column (one thread per column range).
# R[i, j] is true iff states i and j meet.
function build_recurrence(x1, x2, x3, n)
    R = Matrix{Bool}(undef, n, n)
    col_counts = Vector{Int64}(undef, n)
    Threads.@threads for j in 1:n
        cnt = Int64(0)
        xj1 = x1[j]; xj2 = x2[j]; xj3 = x3[j]
        @inbounds for i in 1:n
            if abs(i - j) < MINSEP
                R[i, j] = false
            else
                if abs(x1[i] - xj1) > THRESH
                    R[i, j] = false
                elseif abs(x2[i] - xj2) > THRESH
                    R[i, j] = false
                elseif abs(x3[i] - xj3) > THRESH
                    R[i, j] = false
                else
                    R[i, j] = true
                    cnt += 1
                end
            end
        end
        col_counts[j] = cnt
    end
    return R, col_counts
end

# Histogram of maximal diagonal runs (i-j constant).
# Returns (hist, total_ones_on_long_lines, num_long_lines)
function diagonal_histogram(R, n)
    hist = zeros(Int64, n + 1)  # index = length
    ones_long = Int64(0)
    num_long = Int64(0)
    for d in -(n - 1):(n - 1)  # d = i - j
        i_start = max(1, 1 + d)
        i_end = min(n, n + d)
        run = 0
        for i in i_start:i_end
            j = i - d
            if R[i, j]
                run += 1
            else
                if run >= DIAG_MIN
                    hist[run] += 1
                    ones_long += run
                    num_long += 1
                end
                run = 0
            end
        end
        if run >= DIAG_MIN
            hist[run] += 1
            ones_long += run
            num_long += 1
        end
    end
    return hist, ones_long, num_long
end

function vertical_histogram(R, n)
    hist = zeros(Int64, n + 1)
    ones_long = Int64(0)
    num_long = Int64(0)
    for j in 1:n
        run = 0
        for i in 1:n
            if R[i, j]
                run += 1
            else
                if run >= VERT_MIN
                    hist[run] += 1
                    ones_long += run
                    num_long += 1
                end
                run = 0
            end
        end
        if run >= VERT_MIN
            hist[run] += 1
            ones_long += run
            num_long += 1
        end
    end
    return hist, ones_long, num_long
end

function stats_from_hist(hist, ones_long, num_long)
    if num_long == 0
        return 0.0, 0, 0.0
    end
    mx = 0
    for len in 1:length(hist)-1
        if hist[len] > 0 && len > mx
            mx = len
        end
    end
    entropy = 0.0
    for len in 1:length(hist)-1
        if hist[len] > 0
            p = hist[len] / num_long
            entropy -= p * log(p)
        end
    end
    return ones_long / num_long, mx, entropy
end

# Adjacency bitsets: adj[v, w] has bit (i-1) % 64 set iff R[i, v].
function build_adjacency(R, n)
    W = (n + 63) ÷ 64
    adj = zeros(UInt64, n, W)
    Threads.@threads for v in 1:n
        for i in 1:n
            if R[i, v]
                adj[v, (i - 1) ÷ 64 + 1] |= UInt64(1) << ((i - 1) % 64)
            end
        end
    end
    return adj, W
end

function degrees_from_adj(adj, W)
    deg = Vector{Int64}(undef, size(adj, 1))
    for v in 1:size(adj, 1)
        c = Int64(0)
        for w in 1:W
            c += count_ones(adj[v, w])
        end
        deg[v] = c
    end
    return deg
end

# Enumerate edges (u < v) from adjacency bitsets.
function build_edges(adj, n, W)
    edges = Vector{Tuple{Int,Int}}()
    # rough capacity
    sizehint!(edges, 9_000_000)
    for u in 1:n
        for w in 1:W
            word = adj[u, w]
            while word != 0
                b = trailing_zeros(word)
                v = (w - 1) * 64 + b + 1
                if v > u
                    push!(edges, (u, v))
                end
                word &= word - 1
            end
        end
    end
    return edges
end

# For each edge, count common neighbours via bitset intersection.
# Sum over edges = 3 * (number of triangles).
function triangle_edge_sum(adj, W, edges)
    m = length(edges)
    partials = Vector{Int64}(undef, m)
    Threads.@threads for idx in 1:m
        local_sum = Int64(0)
        u, v = edges[idx]
        for w in 1:W
            local_sum += count_ones(adj[u, w] & adj[v, w])
        end
        partials[idx] = local_sum
    end
    return sum(partials)
end

function main()
    s = read_signal("signal.csv")
    @assert length(s) == 20000
    x1, x2, x3 = build_states(s)
    n = NSTATE
    @assert length(x1) == n

    R, col_counts = build_recurrence(x1, x2, x3, n)
    ones = sum(col_counts)

    # Number of cells with |i-j| >= MINSEP
    excluded = Int64(n)  # d = 0
    for d in 1:(MINSEP - 1)
        excluded += 2 * Int64(n - d)
    end
    denom_cells = Int64(n) * Int64(n) - excluded
    rate = ones / denom_cells

    dhist, d_ones, d_num = diagonal_histogram(R, n)
    d_mean, d_max, entropy = stats_from_hist(dhist, d_ones, d_num)
    determinism = d_num == 0 ? 0.0 : d_ones / ones

    vhist, v_ones, v_num = vertical_histogram(R, n)
    v_mean, v_max, _ = stats_from_hist(vhist, v_ones, v_num)
    laminarity = v_num == 0 ? 0.0 : v_ones / ones

    adj, W = build_adjacency(R, n)
    deg = degrees_from_adj(adj, W)
    denom_triples = Int64(0)
    for d in deg
        denom_triples += d * (d - 1)
    end
    edges = build_edges(adj, n, W)
    edge_common = triangle_edge_sum(adj, W, edges)
    # numerator = 6 * triangles = 2 * edge_common
    numer_triples = 2 * edge_common
    transitivity = denom_triples == 0 ? 0.0 : numer_triples / denom_triples

    open("results.json", "w") do io
        write(io, "{")
        write(io, "\"ones\": " * string(ones) * ", ")
        write(io, "\"rate\": " * @sprintf("%.17g", rate) * ", ")
        write(io, "\"determinism\": " * @sprintf("%.17g", determinism) * ", ")
        write(io, "\"diagonal_mean\": " * @sprintf("%.17g", d_mean) * ", ")
        write(io, "\"diagonal_max\": " * string(d_max) * ", ")
        write(io, "\"entropy\": " * @sprintf("%.17g", entropy) * ", ")
        write(io, "\"laminarity\": " * @sprintf("%.17g", laminarity) * ", ")
        write(io, "\"vertical_mean\": " * @sprintf("%.17g", v_mean) * ", ")
        write(io, "\"vertical_max\": " * string(v_max) * ", ")
        write(io, "\"transitivity\": " * @sprintf("%.17g", transitivity))
        write(io, "}")
    end
end

main()

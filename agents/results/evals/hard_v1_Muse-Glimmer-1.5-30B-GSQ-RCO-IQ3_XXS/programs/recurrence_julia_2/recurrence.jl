using Printf

# Read the signal. s is 1-based in Julia; s[1] is the first measurement.
function read_signal(path::String)
    lines = split(read(path, String), '\n'; keepempty=false)
    # First line is the header "value".
    vals = Int[]
    sizehint!(vals, length(lines) - 1)
    for k in 2:length(lines)
        v = strip(lines[k])
        isempty(v) && continue
        push!(vals, parse(Int, v))
    end
    return vals
end

# Build states and the recurrence matrix R and neighbour bitsets.
# State idx (1-based) corresponds to i = idx-1 in the statement:
#   (s[i], s[i+25], s[i+50]) with 0-based s.
# In 1-based Julia indices this is (s[idx], s[idx+25], s[idx+50]).
# R[idx, jdx] is 1 iff the Chebyshev distance <= 1400 and |i-j| >= 118.
# bits[idx, w] holds the neighbours of idx in 64-bit words.
# The outer loop is over word-blocks (64 columns at a time) so that
# different threads never write to the same bits column at the same time.
function build_recurrence(s::Vector{Int})
    n = length(s) - 50          # 19950 states
    R = falses(n, n)
    W = (n + 63) ÷ 64
    bits = zeros(UInt64, n, W)
    ones_count = Ref{Int64}(0)

    # Process one word-block: columns j = (w-1)*64+1 .. min(w*64, n).
    function process_block(w::Int)
        local_ones = Int64(0)
        j_start = (w - 1) * 64 + 1
        j_end = min(w * 64, n)
        for j in j_start:j_end
            # State j components (1-based Julia indices).
            sj1 = s[j]
            sj2 = s[j + 25]
            sj3 = s[j + 50]
            bit = UInt64(1) << ((j - 1) % 64)
            for i in 1:n
                if abs(i - j) < 118
                    continue
                end
                # Chebyshev distance.
                if abs(s[i] - sj1) > 1400
                    continue
                end
                if abs(s[i + 25] - sj2) > 1400
                    continue
                end
                if abs(s[i + 50] - sj3) > 1400
                    continue
                end
                R[i, j] = true
                bits[i, w] |= bit
                local_ones += 1
            end
        end
        return local_ones
    end

    # Per-block results, summed afterwards (no shared mutable counter).
    block_ones = zeros(Int64, W)
    Threads.@threads for w in 1:W
        block_ones[w] = process_block(w)
    end
    ones_count[] = sum(block_ones)
    return n, R, bits, ones_count[]
end

# Diagonal lines: runs along j - i = constant.
# Returns a histogram: dict length -> number of lines, for lengths >= 20.
function diagonal_histogram(R::AbstractMatrix{Bool}, n::Int, minlen::Int)
    hist = Dict{Int,Int}()
    diag_ones = Int64(0)
    for d in -(n - 1):(n - 1)
        i_lo = max(1, 1 - d)
        i_hi = min(n, n - d)
        run = 0
        for i in i_lo:i_hi
            if R[i, i + d]
                run += 1
            else
                if run >= minlen
                    diag_ones += run
                    hist[run] = get(hist, run, 0) + 1
                end
                run = 0
            end
        end
        if run >= minlen
            diag_ones += run
            hist[run] = get(hist, run, 0) + 1
        end
    end
    return diag_ones, hist
end

# Vertical lines: runs down a single column.
# Per-column histograms are accumulated into a shared histogram with a lock
# only at the end of each column; the per-column work is parallel.
function vertical_histogram(R::AbstractMatrix{Bool}, n::Int, minlen::Int)
    hist = Dict{Int,Int}()
    total_ones = Int64(0)
    for j in 1:n
        run = 0
        for i in 1:n
            if R[i, j]
                run += 1
            else
                if run >= minlen
                    total_ones += run
                    hist[run] = get(hist, run, 0) + 1
                end
                run = 0
            end
        end
        if run >= minlen
            total_ones += run
            hist[run] = get(hist, run, 0) + 1
        end
    end
    return total_ones, hist
end

# Summary statistics from a length histogram (lengths already filtered).
function line_stats(hist::Dict{Int,Int})
    total_lines = sum(values(hist); init=0)
    if total_lines == 0
        return 0.0, 0, 0.0
    end
    total_len = sum(len * c for (len, c) in hist; init=0)
    mean_len = total_len / total_lines
    max_len = maximum(keys(hist))
    entropy = 0.0
    for c in values(hist)
        p = c / total_lines
        entropy -= p * log(p)
    end
    return mean_len, max_len, entropy
end

# Transitivity with bitsets.
# For each i, for each neighbour j of i, count |N(i) intersect N(j)|.
# Summing over j counts ordered pairs (j,k), j,k in N(i), j != k,
# with j meeting k (j cannot be in N(j) because self-recurrence is excluded,
# and i is not in N(i), so the intersection counts exactly the desired pairs).
function transitivity(bits::Matrix{UInt64}, n::Int)
    W = size(bits, 2)
    num_per_i = zeros(Int64, n)
    den_per_i = zeros(Int64, n)

    Threads.@threads for i in 1:n
        # Extract the neighbours of i from its bitset words.
        neighbours = Int[]
        for w in 1:W
            word = bits[i, w]
            while word != 0
                b = trailing_zeros(word)
                j = (w - 1) * 64 + b + 1
                if j <= n
                    push!(neighbours, j)
                end
                word &= word - 1
            end
        end
        deg = length(neighbours)
        den_per_i[i] = Int64(deg) * Int64(deg - 1)
        local_num = Int64(0)
        for j in neighbours
            inter = Int64(0)
            for w in 1:W
                inter += count_ones(bits[i, w] & bits[j, w])
            end
            local_num += inter
        end
        num_per_i[i] = local_num
    end
    return sum(num_per_i), sum(den_per_i)
end

function main()
    s = read_signal("signal.csv")
    n, R, bits, ones = build_recurrence(s)

    # Denominator of rate: number of cells with |i-j| >= 118.
    denom_rate = Int64(n) * Int64(n)
    for d in -117:117
        denom_rate -= Int64(n - abs(d))
    end
    rate = ones / denom_rate

    diag_ones, diag_hist = diagonal_histogram(R, n, 20)
    determinism = diag_ones / ones
    diag_mean, diag_max, entropy = line_stats(diag_hist)

    vert_ones, vert_hist = vertical_histogram(R, n, 5)
    laminarity = vert_ones / ones
    vert_mean, vert_max, _ = line_stats(vert_hist)

    num, den = transitivity(bits, n)
    trans = den == 0 ? 0.0 : num / den

    # Write results.json with at least 12 significant digits.
    open("results.json", "w") do io
        write(io, "{")
        write(io, "\"ones\": " * string(ones) * ", ")
        write(io, "\"rate\": " * @sprintf("%.17g", rate) * ", ")
        write(io, "\"determinism\": " * @sprintf("%.17g", determinism) * ", ")
        write(io, "\"diagonal_mean\": " * @sprintf("%.17g", diag_mean) * ", ")
        write(io, "\"diagonal_max\": " * string(diag_max) * ", ")
        write(io, "\"entropy\": " * @sprintf("%.17g", entropy) * ", ")
        write(io, "\"laminarity\": " * @sprintf("%.17g", laminarity) * ", ")
        write(io, "\"vertical_mean\": " * @sprintf("%.17g", vert_mean) * ", ")
        write(io, "\"vertical_max\": " * string(vert_max) * ", ")
        write(io, "\"transitivity\": " * @sprintf("%.17g", trans))
        write(io, "}")
    end
end

main()

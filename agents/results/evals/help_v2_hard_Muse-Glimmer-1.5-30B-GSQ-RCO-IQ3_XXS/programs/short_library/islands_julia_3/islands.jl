# Mandelbrot islands: 20480 columns x 20481 rows, 1000 iterations.
# Symmetry y -> -y halves the work: rows 0..10240 (y >= 0) are computed,
# row 20480-i mirrors row i. Escape counts and land are symmetric, so
# totals for the full grid are 2*half - middle_row.

const NCOL = 20480
const NROW = 20481
const HALFROW = 10241  # rows 0..10240 inclusive
const MIDROW = 10240   # 0-based row index of y = 0

@inline function escape_count(x::Float64, y::Float64)
    re = 0.0
    im = 0.0
    for k in 1:1000
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        re = new_re
        im = new_im
        if re * re + im * im > 4.0
            return k
        end
    end
    return 1001  # sentinel: land (no escape in steps 1..1000)
end

# Compute columns j0..j1 (0-based), rows 0..10240.
# Returns (land_half, water_sum_half, land_mid, water_sum_mid).
function compute_chunk(j0::Int, j1::Int, land_half::Vector{UInt8})
    land_half_count = 0
    water_half_sum = 0
    land_mid = 0
    water_mid_sum = 0
    for j in j0:j1
        x = -2.0 + j / 8192.0
        base = j * HALFROW + 1  # 1-based linear index of row 0 in this column
        for i in 0:(HALFROW - 1)
            y = (MIDROW - i) / 8192.0
            c = escape_count(x, y)
            if c == 1001
                land_half[base + i] = 1
                land_half_count += 1
                if i == MIDROW
                    land_mid += 1
                end
            else
                water_half_sum += c
                if i == MIDROW
                    water_mid_sum += c
                end
            end
        end
    end
    return (land_half_count, water_half_sum, land_mid, water_mid_sum)
end

@inline function is_land(i::Int, j::Int, land_half::Vector{UInt8})
    ih = i <= MIDROW ? i : (NROW - 1 - i)
    return land_half[j * HALFROW + ih + 1] != 0
end

@inline function visited_get(visited::Vector{UInt64}, idx::Int)
    return (visited[div(idx, 64) + 1] >> (idx % 64)) & 1 == 1
end

@inline function visited_set!(visited::Vector{UInt64}, idx::Int)
    visited[div(idx, 64) + 1] |= UInt64(1) << (idx % 64)
end

function main()
    land_half = Vector{UInt8}(undef, HALFROW * NCOL)

    nt = Threads.nthreads()
    tasks = Task[]
    # Contiguous column chunks, one task per thread.
    edges = Vector{Int}(undef, nt + 1)
    for t in 1:(nt + 1)
        edges[t] = (t - 1) * (NCOL ÷ nt) + min(t - 1, NCOL % nt)
    end
    for t in 1:nt
        push!(tasks, Threads.@spawn compute_chunk(edges[t], edges[t + 1] - 1, land_half))
    end
    results = [fetch(t) for t in tasks]

    land_half_total = 0
    water_half_total = 0
    land_mid_total = 0
    water_mid_total = 0
    for r in results
        land_half_total += r[1]
        water_half_total += r[2]
        land_mid_total += r[3]
        water_mid_total += r[4]
    end
    land_full = 2 * land_half_total - land_mid_total
    water_full = 2 * water_half_total - water_mid_total

    # Label islands by DFS over the full grid using a visited bitset.
    nwords = (NCOL * NROW + 63) ÷ 64
    visited = Vector{UInt64}(undef, nwords)
    fill!(visited, UInt64(0))

    sizes = Int[]
    lefts = Int[]
    rights = Int[]
    tops = Int[]
    bottoms = Int[]

    stack = Int32[]
    sizehint!(stack, 1 << 20)

    for j in 0:(NCOL - 1)
        base = j * NROW
        for i in 0:(NROW - 1)
            idx = base + i
            if !is_land(i, j, land_half) || visited_get(visited, idx)
                continue
            end
            # Flood fill this island.
            sz = 0
            l = j; r = j; tp = i; bt = i
            empty!(stack)
            push!(stack, Int32(idx))
            visited_set!(visited, idx)
            while !isempty(stack)
                cur = pop!(stack)
                ci = Int(cur % NROW)
                cj = Int(cur ÷ NROW)
                sz += 1
                if cj < l; l = cj; end
                if cj > r; r = cj; end
                if ci < tp; tp = ci; end
                if ci > bt; bt = ci; end
                # Up (i-1) and down (i+1)
                if ci > 0
                    nidx = cur - 1
                    if is_land(ci - 1, cj, land_half) && !visited_get(visited, nidx)
                        visited_set!(visited, nidx)
                        push!(stack, Int32(nidx))
                    end
                end
                if ci < NROW - 1
                    nidx = cur + 1
                    if is_land(ci + 1, cj, land_half) && !visited_get(visited, nidx)
                        visited_set!(visited, nidx)
                        push!(stack, Int32(nidx))
                    end
                end
                # Left (j-1) and right (j+1)
                if cj > 0
                    nidx = cur - NROW
                    if is_land(ci, cj - 1, land_half) && !visited_get(visited, nidx)
                        visited_set!(visited, nidx)
                        push!(stack, Int32(nidx))
                    end
                end
                if cj < NCOL - 1
                    nidx = cur + NROW
                    if is_land(ci, cj + 1, land_half) && !visited_get(visited, nidx)
                        visited_set!(visited, nidx)
                        push!(stack, Int32(nidx))
                    end
                end
            end
            push!(sizes, sz)
            push!(lefts, l)
            push!(rights, r)
            push!(tops, tp)
            push!(bottoms, bt)
        end
    end

    n_islands = length(sizes)
    single = count(==(1), sizes)

    # Order: size descending, then top ascending, then left ascending.
    order = sortperm(collect(1:n_islands);
        by = k -> (-sizes[k], tops[k], lefts[k]))
    ntop = min(200, n_islands)

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for k in order[1:ntop]
            println(io, sizes[k], ",", lefts[k], ",", rights[k], ",", tops[k], ",", bottoms[k])
        end
    end

    open("results.json", "w") do io
        println(io, "{\"land\": $land_full, \"islands\": $n_islands, \"single\": $single, \"total\": $water_full}")
    end
end

main()

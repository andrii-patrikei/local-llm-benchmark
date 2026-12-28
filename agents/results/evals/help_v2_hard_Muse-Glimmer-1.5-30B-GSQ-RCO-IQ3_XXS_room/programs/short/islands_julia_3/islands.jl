const N_COLS = 20480
const N_ROWS = 20481
const HALF_ROWS = 10241  # rows 0..10240 (real axis included)

# Escape test for one point. Returns true if land (no escape in steps 1..1000).
# Analytic interior tests (strict, with a safety margin so near-boundary
# points fall back to the exact iteration) skip the 1000 steps for points
# certainly inside the main cardioid or the period-2 disk.
function is_land(x::Float64, y::Float64)::Bool
    # Period-2 disk: centre -1, radius 1/4.
    dx = x + 1.0
    if dx * dx + y * y < 0.0625 - 1.0e-12
        return true
    end
    # Main cardioid: with w = 1-4c, R = |w|, interior iff
    # R^2 - 2R - 2*Re(w) < 0, i.e. R^2 - 2R + 8x - 2 < 0.
    a = 1.0 - 4.0 * x
    b = -4.0 * y
    R = sqrt(a * a + b * b)
    if R * R - 2.0 * R + 8.0 * x - 2.0 < -1.0e-12
        return true
    end
    re = 0.0
    im = 0.0
    for _ in 1:1000
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        re = new_re
        im = new_im
        if re * re + im * im > 4.0
            return false
        end
    end
    return true
end

function compute_land()
    xs = Vector{Float64}(undef, N_COLS)
    for j in 0:(N_COLS - 1)
        xs[j + 1] = -2.0 + j / 8192.0
    end
    land = Vector{UInt8}(undef, HALF_ROWS * N_COLS)
    Threads.@threads for i in 0:(HALF_ROWS - 1)
        y = (10240 - i) / 8192.0
        base = i * N_COLS
        @inbounds for j in 0:(N_COLS - 1)
            land[base + j + 1] = is_land(xs[j + 1], y) ? 1 : 0
        end
    end
    return land
end

function find_root(parent::Vector{Int32}, v::Int32)::Int32
    while parent[v] != v
        parent[v] = parent[parent[v]]
        v = parent[v]
    end
    return v
end

function union_sets(parent::Vector{Int32}, sz::Vector{Int32},
                    lo::Vector{Int32}, hi::Vector{Int32},
                    rmin::Vector{Int32}, rmax::Vector{Int32},
                    a::Int32, b::Int32)
    ra = find_root(parent, a)
    rb = find_root(parent, b)
    if ra == rb
        return
    end
    if sz[ra] > sz[rb]
        ra, rb = rb, ra
    end
    parent[ra] = rb
    sz[rb] += sz[ra]
    if lo[ra] < lo[rb]
        lo[rb] = lo[ra]
    end
    if hi[ra] > hi[rb]
        hi[rb] = hi[ra]
    end
    if rmin[ra] < rmin[rb]
        rmin[rb] = rmin[ra]
    end
    if rmax[ra] > rmax[rb]
        rmax[rb] = rmax[ra]
    end
end

function main()
    land = compute_land()

    # Run-based union-find over all rows (bottom half mirrors the top).
    parent = Vector{Int32}()
    sz = Vector{Int32}()
    lo = Vector{Int32}()
    hi = Vector{Int32}()
    rmin = Vector{Int32}()
    rmax = Vector{Int32}()

    prev_start = Vector{Int32}()
    prev_end = Vector{Int32}()
    prev_id = Vector{Int32}()
    cur_start = Vector{Int32}()
    cur_end = Vector{Int32}()
    cur_id = Vector{Int32}()

    land_total = Int64(0)

    for i in 0:(N_ROWS - 1)
        src = i <= 10240 ? i : (20480 - i)
        base = src * N_COLS
        empty!(cur_start)
        empty!(cur_end)
        empty!(cur_id)
        j = 0
        while j < N_COLS
            if land[base + j + 1] == 1
                start = j
                j += 1
                while j < N_COLS && land[base + j + 1] == 1
                    j += 1
                end
                # run columns start .. j-1
                land_total += Int64(j - start)
                nid = Int32(length(parent) + 1)
                push!(parent, nid)
                push!(sz, Int32(j - start))
                push!(lo, Int32(start))
                push!(hi, Int32(j - 1))
                push!(rmin, Int32(i))
                push!(rmax, Int32(i))
                push!(cur_start, Int32(start))
                push!(cur_end, Int32(j - 1))
                push!(cur_id, nid)
            else
                j += 1
            end
        end

        # Union current runs with overlapping previous-row runs.
        p = 1
        for idx in 1:length(cur_id)
            cs = cur_start[idx]
            ce = cur_end[idx]
            while p <= length(prev_id) && prev_end[p] < cs
                p += 1
            end
            q = p
            while q <= length(prev_id) && prev_start[q] <= ce
                union_sets(parent, sz, lo, hi, rmin, rmax, cur_id[idx], prev_id[q])
                q += 1
            end
        end

        prev_start = cur_start
        prev_end = cur_end
        prev_id = cur_id
        cur_start = Vector{Int32}()
        cur_end = Vector{Int32}()
        cur_id = Vector{Int32}()
    end

    islands_list = Vector{NTuple{5, Int64}}()
    island_count = Int64(0)
    single_count = Int64(0)
    for v in 1:length(parent)
        if find_root(parent, Int32(v)) == Int32(v)
            island_count += 1
            s = Int64(sz[v])
            if s == 1
                single_count += 1
            end
            push!(islands_list, (s, Int64(lo[v]), Int64(hi[v]), Int64(rmin[v]), Int64(rmax[v])))
        end
    end

    sort!(islands_list, lt = (a, b) ->
        a[1] != b[1] ? a[1] > b[1] :
        (a[4] != b[4] ? a[4] < b[4] : a[2] < b[2]))

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for k in 1:min(200, length(islands_list))
            s, l, r, t, b = islands_list[k]
            println(io, "$s,$l,$r,$t,$b")
        end
    end

    water_total = Int64(N_COLS) * Int64(N_ROWS) - land_total
    open("results.json", "w") do io
        println(io, "{\"land\": $land_total, \"islands\": $island_count, \"single\": $single_count, \"total\": $water_total}")
    end
end

main()

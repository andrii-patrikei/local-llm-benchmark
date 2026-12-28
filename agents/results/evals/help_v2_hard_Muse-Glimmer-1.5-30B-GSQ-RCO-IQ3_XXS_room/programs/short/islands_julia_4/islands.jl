const COLS = 20480
const ROWS = 20481
const HALF_ROWS = 10241
const MAX_ITER = 1000

# Classify one point. Returns (is_land, escape_count).
# Escape count is the first step k with |z| > 2, or 0 for land.
@inline function classify_point(x::Float64, y::Float64)
    # Step 1: z = c
    if x * x + y * y > 4.0
        return false, 1
    end
    # Period-2 bulb: disk centred at -1, radius 1/4.
    # Margin keeps floating-point error far from the boundary.
    dx = x + 1.0
    if dx * dx + y * y < 0.0625 - 1.0e-12
        return true, 0
    end
    # Main cardioid interior (q test). Margin again.
    if -0.75 < x < 0.25 && abs(y) < 1.0
        q = (x - 0.25) * (x - 0.25) + y * y
        if 0.25 * y * y - q * (q + (x - 0.25)) > 1.0e-12
            return true, 0
        end
    end
    re = x
    im = y
    for k in 2:MAX_ITER
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        if new_re * new_re + new_im * new_im > 4.0
            return false, k
        end
        re = new_re
        im = new_im
    end
    return true, 0
end

function classify_rows(land::Vector{UInt8})
    nthreads = Threads.maxthreadid()
    thread_sum = zeros(UInt64, nthreads)
    thread_nonaxis = zeros(UInt64, nthreads)
    Threads.@threads for i in 1:HALF_ROWS
        tid = Threads.threadid()
        local_sum = UInt64(0)
        local_nonaxis = UInt64(0)
        base = (i - 1) * COLS
        y = (10240 - (i - 1)) / 8192.0
        for j in 0:(COLS - 1)
            x = -2.0 + j / 8192.0
            is_land, cnt = classify_point(x, y)
            land[base + j + 1] = is_land ? UInt8(1) : UInt8(0)
            if !is_land
                local_sum += cnt
                if i <= 10240  # 0-based row < 10240, i.e. i-1 < 10240
                    local_nonaxis += cnt
                end
            end
        end
        thread_sum[tid] += local_sum
        thread_nonaxis[tid] += local_nonaxis
    end
    return sum(thread_sum) + sum(thread_nonaxis)
end

function find_root(parent::Vector{Int32}, x::Int32)
    r = x
    while parent[r] != r
        r = parent[r]
    end
    # path compression
    while parent[x] != r
        nxt = parent[x]
        parent[x] = r
        x = nxt
    end
    return r
end

function union_roots(parent::Vector{Int32}, sz::Vector{Int32}, a::Int32, b::Int32)
    ra = find_root(parent, a)
    rb = find_root(parent, b)
    if ra == rb
        return
    end
    if sz[ra] < sz[rb]
        ra, rb = rb, ra
    end
    parent[rb] = ra
    sz[ra] += sz[rb]
end

function main()
    land = Vector{UInt8}(undef, HALF_ROWS * COLS)
    total_water = classify_rows(land)

    run_start = Vector{Int32}()
    run_end = Vector{Int32}()
    run_row = Vector{Int32}()
    parent = Vector{Int32}()
    sz = Vector{Int32}()

    prev_starts = Vector{Int32}()
    prev_ends = Vector{Int32}()
    prev_ids = Vector{Int32}()
    cur_starts = Vector{Int32}()
    cur_ends = Vector{Int32}()
    cur_ids = Vector{Int32}()

    for i_full in 0:(ROWS - 1)
        half_row = i_full <= 10240 ? i_full : 20480 - i_full
        base = half_row * COLS
        empty!(cur_starts)
        empty!(cur_ends)
        empty!(cur_ids)
        j = 0
        while j < COLS
            if land[base + j + 1] != 0
                start = j
                while j < COLS && land[base + j + 1] != 0
                    j += 1
                end
                finish = j - 1
                push!(cur_starts, Int32(start))
                push!(cur_ends, Int32(finish))
                id = Int32(length(parent) + 1)
                push!(parent, id)
                push!(sz, Int32(1))
                push!(run_start, Int32(start))
                push!(run_end, Int32(finish))
                push!(run_row, Int32(i_full))
                push!(cur_ids, id)
            else
                j += 1
            end
        end
        # Union current runs with previous row runs (interval overlap).
        p = 1
        for ci in 1:length(cur_ids)
            while p <= length(prev_ids) && prev_ends[p] < cur_starts[ci]
                p += 1
            end
            q = p
            while q <= length(prev_ids) && prev_starts[q] <= cur_ends[ci]
                if prev_ends[q] >= cur_starts[ci]
                    union_roots(parent, sz, cur_ids[ci], prev_ids[q])
                end
                q += 1
            end
        end
        prev_starts = cur_starts
        prev_ends = cur_ends
        prev_ids = cur_ids
        cur_starts = Vector{Int32}()
        cur_ends = Vector{Int32}()
        cur_ids = Vector{Int32}()
    end

    n_runs = length(run_start)
    agg_size = zeros(Int64, n_runs)
    agg_left = fill(Int32(20480), n_runs)
    agg_right = fill(Int32(-1), n_runs)
    agg_top = fill(Int32(20481), n_runs)
    agg_bottom = fill(Int32(-1), n_runs)
    present = falses(n_runs)
    land_total = Int64(0)
    for id in 1:n_runs
        r = find_root(parent, Int32(id))
        len = Int64(run_end[id] - run_start[id] + 1)
        land_total += len
        if !present[r]
            present[r] = true
            agg_size[r] = len
            agg_left[r] = run_start[id]
            agg_right[r] = run_end[id]
            agg_top[r] = run_row[id]
            agg_bottom[r] = run_row[id]
        else
            agg_size[r] += len
            if run_start[id] < agg_left[r]
                agg_left[r] = run_start[id]
            end
            if run_end[id] > agg_right[r]
                agg_right[r] = run_end[id]
            end
            if run_row[id] < agg_top[r]
                agg_top[r] = run_row[id]
            end
            if run_row[id] > agg_bottom[r]
                agg_bottom[r] = run_row[id]
            end
        end
    end

    islands = Tuple{Int64,Int32,Int32,Int32,Int32}[]
    single = 0
    for r in 1:n_runs
        if present[r]
            push!(islands, (agg_size[r], agg_left[r], agg_right[r], agg_top[r], agg_bottom[r]))
            if agg_size[r] == 1
                single += 1
            end
        end
    end
    sort!(islands, by = x -> (-x[1], x[4], x[2]))

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for k in 1:min(200, length(islands))
            s, l, rr, t, b = islands[k]
            println(io, "$s,$l,$rr,$t,$b")
        end
    end

    open("results.json", "w") do io
        println(io, "{\"land\": $land_total, \"islands\": $(length(islands)), \"single\": $single, \"total\": $total_water}")
    end
end

main()

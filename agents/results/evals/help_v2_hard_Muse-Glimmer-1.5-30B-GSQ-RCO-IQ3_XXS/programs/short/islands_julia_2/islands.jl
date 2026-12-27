using Printf

const NCOLS = 20480
const NROWS = 20481
const MAXSTEPS = 1000

function compute_chunk!(mask::Matrix{UInt8}, i1::Int, i2::Int)
    water_sum = Int64(0)
    for i in i1:i2
        y = (10240 - (i - 1)) / 8192.0
        y2 = y * y
        for j in 1:NCOLS
            x = -2.0 + (j - 1) / 8192.0
            is_land = false
            # Conservative interior shortcuts (strict margin 1e-10).
            # Main cardioid:
            dx = x - 0.25
            q = dx * dx + y2
            if q * (q + dx) < 0.25 * y2 * (1.0 - 1e-10)
                is_land = true
            elseif (x + 1.0) * (x + 1.0) + y2 < 0.0625 * (1.0 - 1e-10)
                # period-2 bulb
                is_land = true
            else
                re = 0.0
                im = 0.0
                escaped = false
                cnt = 0
                for step in 1:MAXSTEPS
                    new_re = re * re - im * im + x
                    new_im = 2.0 * re * im + y
                    re = new_re
                    im = new_im
                    cnt = step
                    if new_re * new_re + new_im * new_im > 4.0
                        escaped = true
                        break
                    end
                end
                if escaped
                    water_sum += cnt
                else
                    is_land = true
                end
            end
            mask[j, i] = is_land ? UInt8(1) : UInt8(0)
        end
    end
    return water_sum
end

function find_root(parent::Vector{Int32}, x::Int32)
    # path compression, iterative
    root = x
    while parent[root] != root
        root = parent[root]
    end
    # compress
    while parent[x] != root
        nxt = parent[x]
        parent[x] = root
        x = nxt
    end
    return root
end

function union_roots!(parent::Vector{Int32}, a::Int32, b::Int32)
    ra = find_root(parent, a)
    rb = find_root(parent, b)
    if ra != rb
        # attach larger index under smaller (deterministic, not essential)
        if ra < rb
            parent[rb] = ra
        else
            parent[ra] = rb
        end
    end
end

function main()
    mask = zeros(UInt8, NCOLS, NROWS)
    nt = Threads.nthreads()
    partials = zeros(Int64, nt)
    # Partition rows into nt contiguous chunks
    Threads.@threads for t in 1:nt
        i1 = div((t - 1) * NROWS, nt) + 1
        i2 = div(t * NROWS, nt)
        partials[t] = compute_chunk!(mask, i1, i2)
    end
    water_total = sum(partials)

    # Run-length encoding, union runs of adjacent rows.
    # Vectors preallocated generously; push! grows if needed.
    run_start = Vector{Int32}()
    run_end = Vector{Int32}()
    run_row = Vector{Int32}()
    parent = Vector{Int32}()
    sizehint!(run_start, 4_000_000)
    sizehint!(run_end, 4_000_000)
    sizehint!(run_row, 4_000_000)
    sizehint!(parent, 4_000_000)

    prev_start = Int32[]
    prev_end = Int32[]
    prev_id = Int32[]

    land = Int64(0)
    for i in 1:NROWS
        cur_start = Int32[]
        cur_end = Int32[]
        cur_id = Int32[]
        j = 1
        while j <= NCOLS
            if mask[j, i] != 0
                s = j
                while j <= NCOLS && mask[j, i] != 0
                    j += 1
                end
                e = j - 1
                land += Int64(e - s + 1)
                id = length(parent) + 1
                push!(run_start, Int32(s))
                push!(run_end, Int32(e))
                push!(run_row, Int32(i))
                push!(parent, Int32(id))
                push!(cur_start, Int32(s))
                push!(cur_end, Int32(e))
                push!(cur_id, Int32(id))
            else
                j += 1
            end
        end
        # Union with previous row runs (both sorted by start)
        pi = 1
        for ci in 1:length(cur_start)
            s = cur_start[ci]
            e = cur_end[ci]
            # advance pi while prev run ends before s
            while pi <= length(prev_start) && prev_end[pi] < s
                pi += 1
            end
            k = pi
            while k <= length(prev_start) && prev_start[k] <= e
                union_roots!(parent, cur_id[ci], prev_id[k])
                k += 1
            end
        end
        prev_start = cur_start
        prev_end = cur_end
        prev_id = cur_id
    end

    nruns = length(parent)
    agg_size = zeros(Int32, nruns)  # sizes fit in Int32 (<419M)
    agg_left = fill(Int32(typemax(Int32)), nruns)
    agg_right = zeros(Int32, nruns)
    agg_top = fill(Int32(typemax(Int32)), nruns)
    agg_bottom = zeros(Int32, nruns)

    for idx in 1:nruns
        r = find_root(parent, Int32(idx))
        agg_size[r] += run_end[idx] - run_start[idx] + 1
        if run_start[idx] < agg_left[r]
            agg_left[r] = run_start[idx]
        end
        if run_end[idx] > agg_right[r]
            agg_right[r] = run_end[idx]
        end
        if run_row[idx] < agg_top[r]
            agg_top[r] = run_row[idx]
        end
        if run_row[idx] > agg_bottom[r]
            agg_bottom[r] = run_row[idx]
        end
    end

    # Collect roots
    islands_vec = Tuple{Int32,Int32,Int32,Int32,Int32}[]
    sizehint!(islands_vec, 100000)
    n_islands = 0
    single = 0
    for r in 1:nruns
        if agg_size[r] != 0
            n_islands += 1
            if agg_size[r] == 1
                single += 1
            end
            # convert to 0-based: left/right columns j-1, top/bottom rows i-1
            push!(islands_vec, (agg_size[r], agg_left[r] - 1, agg_right[r] - 1,
                                agg_top[r] - 1, agg_bottom[r] - 1))
        end
    end

    sort!(islands_vec, by = x -> (-x[1], x[4], x[2]))

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for k in 1:min(200, length(islands_vec))
            t = islands_vec[k]
            @printf(io, "%d,%d,%d,%d,%d\n", t[1], t[2], t[3], t[4], t[5])
        end
    end

    open("results.json", "w") do io
        @printf(io, "{\"land\": %d, \"islands\": %d, \"single\": %d, \"total\": %d}\n",
                 land, n_islands, single, water_total)
    end
end

main()

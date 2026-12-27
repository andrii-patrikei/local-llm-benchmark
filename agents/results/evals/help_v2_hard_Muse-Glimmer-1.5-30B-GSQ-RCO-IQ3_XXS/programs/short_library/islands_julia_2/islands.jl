using Base.Threads

const NCOLS = 20480
const NROWS_HALF = 10241  # rows i = 0..10240
const NROWS = 20481

# Return 0 if land (no escape in steps 1..1000), otherwise the first escape step.
# Exact cycle detection: if a new z equals one of the previous 4 z values,
# the deterministic double-precision iteration repeats forever, so it can
# never escape later. This check is performed after the escape test.
function escape_count(x::Float64, y::Float64)::Int
    re = 0.0
    im = 0.0
    p1r = 0.0; p1i = 0.0
    p2r = 0.0; p2i = 0.0
    p3r = 0.0; p3i = 0.0
    p4r = 0.0; p4i = 0.0
    for k in 1:1000
        nr = re * re - im * im + x
        ni = 2.0 * re * im + y
        if nr * nr + ni * ni > 4.0
            return k
        end
        if (nr == p1r && ni == p1i) || (nr == p2r && ni == p2i) ||
           (nr == p3r && ni == p3i) || (nr == p4r && ni == p4i)
            return 0
        end
        p4r = p3r; p4i = p3i
        p3r = p2r; p3i = p2i
        p2r = p1r; p2i = p1i
        p1r = re;  p1i = im
        re = nr
        im = ni
    end
    return 0
end

# Compute land for rows i = 0..10240 (y >= 0 half, including real axis).
# half_land[row_idx, col_idx] with row_idx = i+1, col_idx = j+1.
# Julia is column-major, so each column (fixed col_idx) is contiguous.
# Returns (half_land, water_sum_half, water_sum_middle_row).
function compute_half()
    half_land = zeros(UInt8, NROWS_HALF, NCOLS)
    thread_water = zeros(Int64, 32)
    thread_mid = zeros(Int64, 32)
    Threads.@threads for col in 1:NCOLS
        j = col - 1
        x = -2.0 + j / 8192.0
        tid = Threads.threadid()
        local_water = Int64(0)
        local_mid = Int64(0)
        for row in 1:NROWS_HALF
            i = row - 1
            y = (10240 - i) / 8192.0
            c = escape_count(x, y)
            if c == 0
                half_land[row, col] = 1
            else
                local_water += c
                if i == 10240
                    local_mid += c
                end
            end
        end
        thread_water[tid] += local_water
        thread_mid[tid] += local_mid
    end
    return half_land, sum(thread_water), sum(thread_mid)
end

function find_root(parent::Vector{Int32}, a::Int32)::Int32
    root = a
    while parent[root] != root
        root = parent[root]
    end
    while parent[a] != root
        nxt = parent[a]
        parent[a] = root
        a = nxt
    end
    return root
end

function union_labels(parent::Vector{Int32}, sz::Vector{Int32}, a::Int32, b::Int32)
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
    return
end

# Explicit version used by main: same algorithm, with row-start marker.
function build_islands_explicit(half_land::Array{UInt8,2})
    run_left = Int32[]
    run_right = Int32[]
    run_label = Int32[]
    run_top = Int32[]
    parent = Int32[]
    sz = Int32[]

    prev_left = Int32[]
    prev_right = Int32[]
    prev_label = Int32[]

    for i in 0:(NROWS - 1)
        row_half = i <= 10240 ? i : 20480 - i
        r = row_half + 1
        row_start_count = length(run_left)
        j = 0
        while j < NCOLS
            if half_land[r, j + 1] == 1
                start_j = j
                while j < NCOLS && half_land[r, j + 1] == 1
                    j += 1
                end
                end_j = j - 1
                label = Int32(length(parent) + 1)
                push!(run_left, Int32(start_j))
                push!(run_right, Int32(end_j))
                push!(run_label, label)
                push!(run_top, Int32(i))
                push!(parent, label)
                push!(sz, Int32(1))
                pidx = 1
                while pidx <= length(prev_left) && prev_right[pidx] < start_j
                    pidx += 1
                end
                while pidx <= length(prev_left) && prev_left[pidx] <= end_j
                    union_labels(parent, sz, label, prev_label[pidx])
                    pidx += 1
                end
            else
                j += 1
            end
        end
        empty!(prev_left)
        empty!(prev_right)
        empty!(prev_label)
        for idx in (row_start_count + 1):length(run_left)
            push!(prev_left, run_left[idx])
            push!(prev_right, run_right[idx])
            push!(prev_label, run_label[idx])
        end
    end

    nruns = length(run_left)
    agg_size = zeros(Int64, nruns)
    agg_left = fill(Int32(typemax(Int32)), nruns)
    agg_right = fill(Int32(0), nruns)
    agg_top = fill(Int32(typemax(Int32)), nruns)
    agg_bottom = fill(Int32(0), nruns)
    for idx in 1:nruns
        root = find_root(parent, run_label[idx])
        agg_size[root] += Int64(run_right[idx] - run_left[idx] + 1)
        if run_left[idx] < agg_left[root]; agg_left[root] = run_left[idx]; end
        if run_right[idx] > agg_right[root]; agg_right[root] = run_right[idx]; end
        if run_top[idx] < agg_top[root]; agg_top[root] = run_top[idx]; end
        if run_top[idx] > agg_bottom[root]; agg_bottom[root] = run_top[idx]; end
    end

    islands = Tuple{Int64,Int32,Int32,Int32,Int32}[]
    for lab in 1:nruns
        if find_root(parent, Int32(lab)) == lab
            push!(islands, (agg_size[lab], agg_left[lab], agg_right[lab], agg_top[lab], agg_bottom[lab]))
        end
    end
    return islands
end

function main()
    half_land, water_half, water_mid = compute_half()
    land_half = count(==(1), half_land)  # count of UInt8 == 1
    # land on middle row (i = 10240, row index 10241)
    land_mid = count(==(1), @view(half_land[NROWS_HALF, :]))
    land_total = 2 * land_half - land_mid
    water_total = 2 * water_half - water_mid

    islands = build_islands_explicit(half_land)

    sort!(islands, by = x -> (-x[1], x[4], x[2]))
    # by above: (-size, top, left) where tuple is (size,left,right,top,bottom)
    # x[4] is top, x[2] is left -- correct.

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for k in 1:min(200, length(islands))
            sz, l, r, t, b = islands[k]
            println(io, "$sz,$l,$r,$t,$b")
        end
    end

    single = count(x -> x[1] == 1, islands)
    open("results.json", "w") do io
        println(io, "{\"land\": $land_total, \"islands\": $(length(islands)), \"single\": $single, \"total\": $water_total}")
    end
    println("land=$land_total islands=$(length(islands)) single=$single total=$water_total")
end

main()

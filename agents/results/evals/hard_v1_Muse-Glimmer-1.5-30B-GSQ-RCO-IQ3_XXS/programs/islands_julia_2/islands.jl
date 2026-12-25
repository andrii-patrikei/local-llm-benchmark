# Mandelbrot island counting.
# Grid: 20480 columns (x = -2 + j/8192), 20481 rows (y = (10240-i)/8192).
# Row i and row 20480-i are conjugates, hence have identical escape counts
# and identical land/water pattern. Only rows 0..10240 are iterated.

const NCOLS = 20480
const NROWS = 20481
const MAXITER = 1000

# Return escape count (1..1000), or 0 for land.
@inline function escape_count(x::Float64, y::Float64)
    re = 0.0
    im = 0.0
    for k in 1:MAXITER
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        re = new_re
        im = new_im
        if re * re + im * im > 4.0
            return k
        end
    end
    return 0
end

# Compute land flags for row i (0-based, 0 <= i <= 10240) into flat,
# at offset i*NCOLS. Return (water_sum, land_count) for this row.
function compute_row_flat!(flat::Vector{UInt8}, i::Int)
    y = (10240 - i) / 8192.0
    base = i * NCOLS
    water_sum = 0
    land_count = 0
    for j in 0:(NCOLS - 1)
        x = -2.0 + j / 8192.0
        c = escape_count(x, y)
        if c == 0
            flat[base + j + 1] = 1
            land_count += 1
        else
            flat[base + j + 1] = 0
            water_sum += c
        end
    end
    return (water_sum, land_count)
end

# Union-find find with path compression (iterative).
@inline function find_root(parent::Vector{Int32}, a::Int32)
    root = a
    while parent[root] != root
        root = parent[root]
    end
    # compress
    while parent[a] != root
        nxt = parent[a]
        parent[a] = root
        a = nxt
    end
    return root
end

# Union two interval ids; merge component aggregates stored at the root.
function union_components!(parent::Vector{Int32},
                          sz::Vector{Int64}, left::Vector{Int32},
                          right::Vector{Int32}, top::Vector{Int32},
                          bottom::Vector{Int32}, a::Int32, b::Int32)
    ra = find_root(parent, a)
    rb = find_root(parent, b)
    if ra == rb
        return
    end
    # attach smaller (by size) under larger
    if sz[ra] < sz[rb]
        ra, rb = rb, ra
    end
    parent[rb] = ra
    sz[ra] += sz[rb]
    if left[rb] < left[ra]; left[ra] = left[rb]; end
    if right[rb] > right[ra]; right[ra] = right[rb]; end
    if top[rb] < top[ra]; top[ra] = top[rb]; end
    if bottom[rb] > bottom[ra]; bottom[ra] = bottom[rb]; end
end

# Process rows sequentially. row_fn(i) (0-based row) must return a
# Vector{Bool} of length NCOLS (it is consumed immediately).
# Returns a vector of (size,left,right,top,bottom) for every island.
function process_components(row_fn, nrows::Int)
    parent = Int32[]
    sz = Int64[]
    left = Int32[]
    right = Int32[]
    top = Int32[]
    bottom = Int32[]
    # previous row intervals: (start, end, id), 0-based columns
    prev = Tuple{Int,Int,Int32}[]
    for i in 0:(nrows - 1)
        row = row_fn(i)
        # build this row's intervals
        cur = Tuple{Int,Int,Int32}[]
        j = 0
        while j < length(row)
            if row[j + 1]
                start = j
                while j + 1 < length(row) && row[j + 2]
                    j += 1
                end
                en = j
                id = Int32(length(parent) + 1)
                push!(parent, id)
                push!(sz, Int64(en - start + 1))
                push!(left, Int32(start))
                push!(right, Int32(en))
                push!(top, Int32(i))
                push!(bottom, Int32(i))
                push!(cur, (start, en, id))
            end
            j += 1
        end
        # union intervals overlapping the previous row
        p = 1
        for (start, en, id) in cur
            while p <= length(prev) && prev[p][2] < start
                p += 1
            end
            q = p
            while q <= length(prev) && prev[q][1] <= en
                union_components!(parent, sz, left, right, top, bottom, id, prev[q][3])
                q += 1
            end
        end
        prev = cur
    end
    # collect distinct roots
    roots = Tuple{Int64,Int32,Int32,Int32,Int32}[]
    for id in 1:length(parent)
        if find_root(parent, Int32(id)) == Int32(id)
            push!(roots, (sz[id], left[id], right[id], top[id], bottom[id]))
        end
    end
    return roots
end

# Helpers used by the entry point below.
function land_row_count(flat::Vector{UInt8}, i::Int)
    base = i * NCOLS
    c = 0
    for j in 1:NCOLS
        if flat[base + j] == 1; c += 1; end
    end
    return c
end
function water_row_sum(flat::Vector{UInt8}, i::Int)
    # water sum of the axis row must be recomputed by iteration
    y = (10240 - i) / 8192.0
    s = 0
    for j in 0:(NCOLS - 1)
        x = -2.0 + j / 8192.0
        c = escape_count(x, y)
        if c != 0; s += c; end
    end
    return s
end

if abspath(PROGRAM_FILE) == @__FILE__
    # Real entry point: compute, then count components, then write files.
    flat = Vector{UInt8}(undef, 10241 * NCOLS)
    # Dynamically scheduled blocks: rows near the real axis cost far more
    # than rows near the top, so static contiguous chunks imbalance badly.
    nblocks = 1024
    water_partial = zeros(Int64, nblocks)
    land_partial = zeros(Int64, nblocks)
    tasks = Task[]
    for b in 1:nblocks
        first_row = div((b - 1) * 10241, nblocks)  # 0-based row
        last_row = div(b * 10241, nblocks) - 1      # inclusive
        push!(tasks, Threads.@spawn begin
            ws = 0
            lc = 0
            for i in first_row:last_row
                w, l = compute_row_flat!(flat, i)
                ws += w
                lc += l
            end
            water_partial[b] = ws
            land_partial[b] = lc
        end)
    end
    for t in tasks
        Threads.wait(t)
    end
    water_top = sum(water_partial)
    land_top = sum(land_partial)
    # Row 10240 is the axis (self-mirror); rows 0..10239 are doubled.
    axis_land = land_row_count(flat, 10240)
    axis_water = water_row_sum(flat, 10240)
    land = 2 * land_top - axis_land
    total_water = 2 * water_top - axis_water

    buf = Vector{Bool}(undef, NCOLS)
    function row_fn(i::Int)
        src = i <= 10240 ? i : 20480 - i
        base = src * NCOLS
        for j in 1:NCOLS
            buf[j] = flat[base + j] == 1
        end
        return buf
    end
    islands = process_components(row_fn, NROWS)
    n_islands = length(islands)
    single = count(t -> t[1] == 1, islands)

    sorted = sort(islands, by = t -> (-t[1], t[4], t[2]))
    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for t in sorted[1:min(200, length(sorted))]
            println(io, "$(t[1]),$(t[2]),$(t[3]),$(t[4]),$(t[5])")
        end
    end
    open("results.json", "w") do io
        println(io, "{\"land\": $land, \"islands\": $n_islands, \"single\": $single, \"total\": $total_water}")
    end
end

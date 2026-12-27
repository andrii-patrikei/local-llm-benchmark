# Count islands in the Mandelbrot set on a 20480 x 20481 grid.
# Only the top half (rows 0..10240) is iterated: row 20480-i is the
# conjugate of row i, so it has the same land/water pattern and the
# same escape counts. The bottom half is rebuilt from the top half.

const COLS = 20480
const TOP_ROWS = 10241          # rows 0..10240, including the real axis
const MIDDLE_ROW_INDEX = TOP_ROWS  # 1-based index of row 10240
const STEP = 1.0 / 8192.0

# Process one row. Returns (runs, land_count, water_sum), where runs
# are (left, right) column intervals of consecutive land points.
function process_row(i::Int)
    y = (10240.0 - i) / 8192.0
    runs = Tuple{Int32, Int32}[]
    land_count = Int64(0)
    water_sum = Int64(0)
    x = -2.0
    in_run = false
    run_start = Int32(0)
    for j in 0:(COLS - 1)
        is_land = false
        water_count = 0
        # Period-2 bulb: disk centred at -1 with radius 1/4.
        # The 1e-7 margin keeps the shortcut away from the boundary,
        # where the point is iterated normally instead.
        dx = x + 1.0
        if dx * dx + y * y < 0.0625 - 1.0e-7
            is_land = true
        elseif -0.75 <= x <= 0.25
            # Main cardioid. With s = sqrt(1-4c), the multipliers are
            # 1 +/- s. The cardioid is min(|1-s|, |1+s|) < 1, which is
            # |s|^2 < 2*|Re(s)|. Writing r = |1-4c| and a = 1-4x,
            # Re(s) = sqrt((r+a)/2), so this is r^2 - 2r - 2a < 0.
            a = 1.0 - 4.0 * x
            b = -4.0 * y
            r = sqrt(a * a + b * b)
            if r * r - 2.0 * r - 2.0 * a < -1.0e-7
                is_land = true
            end
        end
        if !is_land
            re = 0.0
            im = 0.0
            escaped = false
            for k in 1:1000
                new_re = re * re - im * im + x
                new_im = 2.0 * re * im + y
                re = new_re
                im = new_im
                if re * re + im * im > 4.0
                    water_count = k
                    escaped = true
                    break
                end
            end
            if escaped
                water_sum += water_count
            else
                is_land = true
            end
        end
        if is_land
            land_count += 1
            if !in_run
                in_run = true
                run_start = Int32(j)
            end
        else
            if in_run
                push!(runs, (run_start, Int32(j - 1)))
                in_run = false
            end
        end
        x += STEP
    end
    if in_run
        push!(runs, (run_start, Int32(COLS - 1)))
    end
    return (runs, land_count, water_sum)
end

function find_root(parent::Vector{Int32}, x::Int32)
    while parent[x] != x
        parent[x] = parent[parent[x]]
        x = parent[x]
    end
    return x
end

function union_roots!(parent::Vector{Int32}, sz::Vector{Int32}, a::Int32, b::Int32)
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

# Build all islands from the top-half runs, mirroring the top half
# (except the middle row) for the bottom half. Returns a vector of
# (size, left, right, top, bottom) tuples.
function build_islands(top_runs::Vector{Vector{Tuple{Int32, Int32}}})
    # Sequence of (row, runs) for all 20481 rows, top to bottom.
    seq = Vector{Tuple{Int32, Vector{Tuple{Int32, Int32}}}}(undef, 20481)
    for i in 0:10240
        seq[i + 1] = (Int32(i), top_runs[i + 1])
    end
    for i in 10241:20480
        seq[i + 1] = (Int32(i), top_runs[20480 - i + 1])
    end

    lefts = Int32[]
    rights = Int32[]
    rows_of_run = Int32[]
    parent = Int32[]
    sz = Int32[]
    prev_ids = Int32[]
    prev_runs = Tuple{Int32, Int32}[]

    for (row, runs) in seq
        curr_ids = Int32[]
        for (l, r) in runs
            push!(lefts, l)
            push!(rights, r)
            push!(rows_of_run, row)
            push!(parent, Int32(length(parent) + 1))
            push!(sz, Int32(1))
            push!(curr_ids, Int32(length(parent)))
        end
        if !isempty(prev_ids)
            p = 1
            q = 1
            while p <= length(prev_ids) && q <= length(curr_ids)
                pl = prev_runs[p][1]
                pr = prev_runs[p][2]
                cl = runs[q][1]
                cr = runs[q][2]
                if cl > pr
                    p += 1
                elseif pl > cr
                    q += 1
                else
                    union_roots!(parent, sz, prev_ids[p], curr_ids[q])
                    if pr < cr
                        p += 1
                    elseif cr < pr
                        q += 1
                    else
                        p += 1
                        q += 1
                    end
                end
            end
        end
        prev_ids = curr_ids
        prev_runs = runs
    end

    n = length(lefts)
    comp_size = zeros(Int64, n)
    comp_left = zeros(Int32, n)
    comp_right = zeros(Int32, n)
    comp_top = zeros(Int32, n)
    comp_bottom = zeros(Int32, n)
    seen = falses(n)
    for id in 1:n
        root = find_root(parent, Int32(id))
        len = Int64(rights[id] - lefts[id] + 1)
        if !seen[root]
            seen[root] = true
            comp_size[root] = len
            comp_left[root] = lefts[id]
            comp_right[root] = rights[id]
            comp_top[root] = rows_of_run[id]
            comp_bottom[root] = rows_of_run[id]
        else
            comp_size[root] += len
            if lefts[id] < comp_left[root]; comp_left[root] = lefts[id]; end
            if rights[id] > comp_right[root]; comp_right[root] = rights[id]; end
            if rows_of_run[id] < comp_top[root]; comp_top[root] = rows_of_run[id]; end
            if rows_of_run[id] > comp_bottom[root]; comp_bottom[root] = rows_of_run[id]; end
        end
    end

    islands = Tuple{Int64, Int32, Int32, Int32, Int32}[]
    for root in 1:n
        if seen[root]
            push!(islands, (comp_size[root], comp_left[root], comp_right[root],
                            comp_top[root], comp_bottom[root]))
        end
    end
    return islands
end

function island_less(a, b)
    if a[1] != b[1]; return a[1] > b[1]; end
    if a[4] != b[4]; return a[4] < b[4]; end
    if a[2] != b[2]; return a[2] < b[2]; end
    if a[3] != b[3]; return a[3] < b[3]; end
    return a[5] < b[5]
end

function main()
    top_runs = Vector{Vector{Tuple{Int32, Int32}}}(undef, TOP_ROWS)
    row_land = Vector{Int64}(undef, TOP_ROWS)
    row_water = Vector{Int64}(undef, TOP_ROWS)

    Threads.@threads for idx in 1:TOP_ROWS
        runs, lc, ws = process_row(idx - 1)
        top_runs[idx] = runs
        row_land[idx] = lc
        row_water[idx] = ws
    end

    top_excl_land = sum(row_land[1:(TOP_ROWS - 1)])
    top_excl_water = sum(row_water[1:(TOP_ROWS - 1)])
    land_total = 2 * top_excl_land + row_land[MIDDLE_ROW_INDEX]
    water_total = 2 * top_excl_water + row_water[MIDDLE_ROW_INDEX]

    islands = build_islands(top_runs)
    sort!(islands, lt=island_less)

    single_count = count(island -> island[1] == 1, islands)

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for island in islands[1:min(200, length(islands))]
            println(io, "$(island[1]),$(island[2]),$(island[3]),$(island[4]),$(island[5])")
        end
    end

    open("results.json", "w") do io
        println(io, "{\"land\": $(land_total), \"islands\": $(length(islands)), \"single\": $(single_count), \"total\": $(water_total)}")
    end
end

main()

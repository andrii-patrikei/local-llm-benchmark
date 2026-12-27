# Islands in the Mandelbrot set.
# Grid: 20480 columns (j = 0..20479), 20481 rows (i = 0..20480).
# x = -2 + j/8192, y = (10240 - i)/8192. Row 10240 is the real axis.
# The picture is symmetric in y: c and its conjugate give conjugate
# orbits with the same escape step, so only rows 0..10240 are computed
# and the results are mirrored afterwards (see build_full_islands).

const NCOL = 20480
const AXIS_ROW = 10240
const MAX_ROW = 20480
const HALF_ROWS = AXIS_ROW + 1   # rows 0..10240

@inline function in_cardioid_margin(x::Float64, y::Float64)
    # Main cardioid: c = z - z^2 with |z| < 1/2.
    # With a = 1-4x and R = sqrt(a^2 + (4y)^2) = s^2 + 4v^2,
    # where s = 1-2u for z = u + iv, we have s^2 = (R + a)/2.
    # |z| < 1/2 is equivalent to R < 2s. Requiring 2s - R >= 0.01
    # means the attracting fixed point has multiplier |2z| <= sqrt(0.99),
    # far from the boundary, so the floating iteration cannot escape.
    if x < -0.75 || x > 0.25 || abs(y) > 0.5
        return false
    end
    a = 1.0 - 4.0 * x
    R = sqrt(a * a + (4.0 * y) * (4.0 * y))
    s = sqrt((R + a) * 0.5)
    return (2.0 * s - R) >= 0.01
end

@inline function in_period2_margin(x::Float64, y::Float64)
    # Period-2 bulb is the disk |c + 1| < 1/4. Using radius 0.24
    # keeps a safe margin from the boundary.
    dx = x + 1.0
    return dx * dx + y * y <= 0.0576  # 0.24^2
end

# Escape count for one point, exactly as specified:
# z starts at 0, step z = z*z + c, count is the first step with |z| > 2
# (computed as re*re + im*im > 4), steps 1..1000. Land returns 0.
# Shortcuts, all safe for the floating iteration:
#  * main-cardioid / period-2 interior tests with a margin;
#  * exact cycle detection: if a new z equals a previous z, the
#    deterministic iteration repeats forever, so it never escapes.
function escape_count(x::Float64, y::Float64)
    if in_cardioid_margin(x, y) || in_period2_margin(x, y)
        return 0
    end
    re = 0.0
    im = 0.0
    p1_re = NaN
    p1_im = NaN
    p2_re = NaN
    p2_im = NaN
    p3_re = NaN
    p3_im = NaN
    for k in 1:1000
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        if new_re * new_re + new_im * new_im > 4.0
            return k
        end
        if (new_re == re && new_im == im) ||
           (new_re == p1_re && new_im == p1_im) ||
           (new_re == p2_re && new_im == p2_im) ||
           (new_re == p3_re && new_im == p3_im)
            return 0
        end
        p3_re = p2_re
        p3_im = p2_im
        p2_re = p1_re
        p2_im = p1_im
        p1_re = re
        p1_im = im
        re = new_re
        im = new_im
    end
    return 0
end

function push_run(runs_row, runs_left, runs_right, tid, row, left, right)
    push!(runs_row[tid], row)
    push!(runs_left[tid], left)
    push!(runs_right[tid], right)
end

# Process one row i. Land runs are appended to the slot's vectors;
# thread_land / thread_water accumulate counts for that slot.
# The slot is the chunk number (1..nthreads), not Threads.threadid(),
# which can exceed nthreads() in some Julia versions.
function process_row(i::Int, slot::Int, runs_row, runs_left, runs_right,
                    thread_land, thread_water, axis_water)
    tid = slot
    y = (AXIS_ROW - i) / 8192.0
    in_run = false
    run_start = 0
    land_row = Int64(0)
    water_row = Int64(0)
    for j in 0:(NCOL - 1)
        x = -2.0 + j / 8192.0
        c = escape_count(x, y)
        if c == 0
            land_row += 1
            if !in_run
                in_run = true
                run_start = j
            end
        else
            water_row += c
            if in_run
                push_run(runs_row, runs_left, runs_right, tid,
                         Int32(i), Int32(run_start), Int32(j - 1))
                in_run = false
            end
        end
    end
    if in_run
        push_run(runs_row, runs_left, runs_right, tid,
                 Int32(i), Int32(run_start), Int32(NCOL - 1))
    end
    thread_land[tid] += land_row
    thread_water[tid] += water_row
    if i == AXIS_ROW
        axis_water[1] = water_row
    end
    return nothing
end

function compute_half_grid()
    nthreads = Threads.nthreads()
    runs_row = [Vector{Int32}() for _ in 1:nthreads]
    runs_left = [Vector{Int32}() for _ in 1:nthreads]
    runs_right = [Vector{Int32}() for _ in 1:nthreads]
    thread_land = zeros(Int64, nthreads)
    thread_water = zeros(Int64, nthreads)
    axis_water = zeros(Int64, 1)
    # Static contiguous chunks: chunk c processes rows
    # [(c-1)*q + rem ... ], each chunk in its own slot, so the
    # parallel writes never race.
    q = div(HALF_ROWS, nthreads)
    rem = HALF_ROWS - q * nthreads
    Threads.@threads for chunk in 1:nthreads
        start = (chunk - 1) * q + min(chunk - 1, rem)
        stop = start + q + (chunk <= rem ? 1 : 0) - 1
        for i in start:stop
            process_row(i, chunk, runs_row, runs_left, runs_right,
                        thread_land, thread_water, axis_water)
        end
    end
    # Merge thread-local runs and sort by (row, left). This makes the
    # union-find below deterministic regardless of thread scheduling.
    all_runs = NTuple{3, Int32}[]
    for tid in 1:nthreads
        for idx in 1:length(runs_row[tid])
            push!(all_runs, (runs_row[tid][idx], runs_left[tid][idx],
                             runs_right[tid][idx]))
        end
    end
    sort!(all_runs)
    m = length(all_runs)
    rows = Vector{Int32}(undef, m)
    lefts = Vector{Int32}(undef, m)
    rights = Vector{Int32}(undef, m)
    for idx in 1:m
        rows[idx] = all_runs[idx][1]
        lefts[idx] = all_runs[idx][2]
        rights[idx] = all_runs[idx][3]
    end
    land_top = sum(thread_land)
    water_top = sum(thread_water)
    return rows, lefts, rights, land_top, water_top, axis_water[1]
end

function find_root(parent, idx)
    root = idx
    while parent[root] != root
        root = parent[root]
    end
    # Path compression.
    while parent[idx] != root
        nxt = parent[idx]
        parent[idx] = root
        idx = nxt
    end
    return root
end

function union_roots(parent, a, b)
    ra = find_root(parent, a)
    rb = find_root(parent, b)
    if ra != rb
        parent[rb] = ra
    end
    return nothing
end

# Connected components of land in the half grid, using runs.
# Runs in consecutive rows that overlap in a column are neighbours.
function component_stats(rows, lefts, rights)
    m = length(rows)
    parent = Vector{Int32}(undef, m)
    for idx in 1:m
        parent[idx] = Int32(idx)
    end
    prev_indices = Int32[]
    prev_ptr = 1
    prev_row = Int32(-1)
    start = 1
    while start <= m
        grp_end = start
        while grp_end <= m && rows[grp_end] == rows[start]
            grp_end += 1
        end
        grp_end -= 1
        # Rows with no land runs are absent from the list, so the
        # previous group may not be the immediately preceding row.
        # Only union when the rows are consecutive.
        if rows[start] != prev_row + 1
            prev_indices = Int32[]
            prev_ptr = 1
        end
        for idx in start:grp_end
            while prev_ptr <= length(prev_indices) &&
                  rights[prev_indices[prev_ptr]] < lefts[idx]
                prev_ptr += 1
            end
            q = prev_ptr
            while q <= length(prev_indices) &&
                  lefts[prev_indices[q]] <= rights[idx]
                union_roots(parent, idx, prev_indices[q])
                q += 1
            end
        end
        prev_indices = Int32[Int32(x) for x in start:grp_end]
        prev_ptr = 1
        prev_row = rows[start]
        start = grp_end + 1
    end
    comp_size = zeros(Int64, m)
    comp_left = fill(Int32(NCOL), m)
    comp_right = fill(Int32(-1), m)
    comp_top = fill(Int32(20481), m)
    comp_bottom = fill(Int32(-1), m)
    comp_axis = zeros(Int64, m)
    for idx in 1:m
        r = find_root(parent, idx)
        len = Int64(rights[idx] - lefts[idx] + 1)
        comp_size[r] += len
        if lefts[idx] < comp_left[r]
            comp_left[r] = lefts[idx]
        end
        if rights[idx] > comp_right[r]
            comp_right[r] = rights[idx]
        end
        if rows[idx] < comp_top[r]
            comp_top[r] = rows[idx]
        end
        if rows[idx] > comp_bottom[r]
            comp_bottom[r] = rows[idx]
        end
        if rows[idx] == AXIS_ROW
            comp_axis[r] += len
        end
    end
    return comp_size, comp_left, comp_right, comp_top, comp_bottom, comp_axis
end

struct Island
    size::Int64
    left::Int32
    right::Int32
    top::Int32
    bottom::Int32
end

# Mirror half-grid components to the full 20481-row picture.
function build_full_islands(comp_size, comp_left, comp_right,
                           comp_top, comp_bottom, comp_axis)
    islands = Island[]
    for idx in 1:length(comp_size)
        if comp_size[idx] == 0
            continue
        end
        if comp_axis[idx] > 0
            # Component touches the real axis, so its mirror is itself.
            push!(islands, Island(2 * comp_size[idx] - comp_axis[idx],
                                  comp_left[idx], comp_right[idx],
                                  comp_top[idx],
                                  Int32(MAX_ROW - comp_top[idx])))
        else
            # Upper copy and mirrored lower copy are separate islands.
            push!(islands, Island(comp_size[idx], comp_left[idx],
                                  comp_right[idx], comp_top[idx],
                                  comp_bottom[idx]))
            push!(islands, Island(comp_size[idx], comp_left[idx],
                                  comp_right[idx],
                                  Int32(MAX_ROW - comp_bottom[idx]),
                                  Int32(MAX_ROW - comp_top[idx])))
        end
    end
    return islands
end

function island_less(a::Island, b::Island)
    if a.size != b.size
        return a.size > b.size
    end
    if a.top != b.top
        return a.top < b.top
    end
    if a.left != b.left
        return a.left < b.left
    end
    if a.right != b.right
        return a.right < b.right
    end
    return a.bottom < b.bottom
end

function main()
    rows, lefts, rights, land_top, water_top, axis_water = compute_half_grid()
    comp_size, comp_left, comp_right, comp_top, comp_bottom, comp_axis =
        component_stats(rows, lefts, rights)
    axis_land = sum(comp_axis)
    land = 2 * land_top - axis_land
    total = 2 * water_top - axis_water
    islands = build_full_islands(comp_size, comp_left, comp_right,
                                comp_top, comp_bottom, comp_axis)
    sort!(islands, lt=island_less)
    single = 0
    for isl in islands
        if isl.size == 1
            single += 1
        end
    end
    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for k in 1:min(200, length(islands))
            isl = islands[k]
            println(io, "$(isl.size),$(isl.left),$(isl.right),$(isl.top),$(isl.bottom)")
        end
    end
    open("results.json", "w") do io
        println(io, "{\"land\": $land, \"islands\": $(length(islands)), \"single\": $single, \"total\": $total}")
    end
    return nothing
end

main()

const Threads = Base.Threads

const NCOLS = 20480
const NROWS_HALF = 10241  # rows 0..10240, y >= 0
const NROWS = 20481
const MAXITER = 1000

# Cardioid (period-1) and period-2 disk shortcuts, with a safety margin
# from the boundary so floating-point error can never misclassify.
function is_interior_shortcut(x::Float64, y::Float64) :: Bool
    # Period-2 bulb: disk centred at -1, radius 1/4. Use radius 0.24.
    dx = x + 1.0
    if dx * dx + y * y < 0.0576  # 0.24^2
        return true
    end
    # Main cardioid: exists a root z0 of z^2 - z + c = 0 with |z0| < 1/2.
    # Use |z0|^2 < 0.24 (safely below 0.25).
    a = 1.0 - 4.0 * x
    b = -4.0 * y
    r = hypot(a, b)
    # sqrt(a + b*im)
    u = sqrt((r + a) * 0.5)
    v = b == 0.0 ? 0.0 : sign(b) * sqrt((r - a) * 0.5)
    # roots: (1 +/- u)/2 +/- i*v/2  (sign of v tied to +/-)
    # root1 = (1+u)/2 + i*v/2 ; root2 = (1-u)/2 - i*v/2
    r1 = (1.0 + u) * 0.5
    r2 = (1.0 - u) * 0.5
    hv = v * 0.5
    if r1 * r1 + hv * hv < 0.24 || r2 * r2 + hv * hv < 0.24
        return true
    end
    return false
end

# Returns escape count 1..1000, or 0 if land.
# z starts at 0.
function escape_count(x::Float64, y::Float64) :: Int
    if is_interior_shortcut(x, y)
        return 0
    end
    re = 0.0
    im = 0.0
    prev_re = 0.0  # z two steps ago (initially the starting 0)
    prev_im = 0.0
    for k in 1:MAXITER
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        if new_re * new_re + new_im * new_im > 4.0
            return k
        end
        # Exact cycle of period 1 or 2 in floating point => bounded forever.
        if new_re == re && new_im == im
            return 0
        end
        if k >= 2 && new_re == prev_re && new_im == prev_im
            return 0
        end
        prev_re = re
        prev_im = im
        re = new_re
        im = new_im
    end
    return 0
end

function compute_columns!(land::Vector{UInt8}, water_sums::Vector{Int64}, col_begin::Int, col_end::Int, tid::Int)
    # columns col_begin..col_end-1 (0-based), rows 0..10240
    for j in col_begin:(col_end - 1)
        x = -2.0 + j / 8192.0
        base = j * NROWS_HALF + 1  # Julia 1-based, column-major: index = j*NROWS_HALF + i + 1
        s = Int64(0)
        for i in 0:(NROWS_HALF - 1)
            y = (10240 - i) / 8192.0
            c = escape_count(x, y)
            if c == 0
                land[base + i] = 1
            else
                s += c
            end
        end
        water_sums[tid] += s
    end
end

function compute_land()
    land = zeros(UInt8, NCOLS * NROWS_HALF)
    nthreads = Threads.nthreads()
    water_sums = zeros(Int64, max(nthreads, 1))
    # Partition columns into nthreads chunks
    chunk = div(NCOLS, nthreads)
    Threads.@threads for t in 1:nthreads
        start = (t - 1) * chunk
        stop = t == nthreads ? NCOLS : t * chunk
        compute_columns!(land, water_sums, start, stop, t)
    end
    return land, sum(water_sums)
end

struct HalfIsland
    size::Int64
    left::Int
    right::Int
    top::Int
    bottom::Int
    axis::Int  # number of points on row 10240
end

function label_half(land::Vector{UInt8})
    islands = HalfIsland[]
    stack = Int[]
    # Scan column by column (contiguous in row).
    for j in 0:(NCOLS - 1)
        base = j * NROWS_HALF + 1
        for i in 0:(NROWS_HALF - 1)
            idx = base + i
            if land[idx] == 0
                continue
            end
            # Flood fill this component; mark visited by clearing land.
            empty!(stack)
            push!(stack, idx)
            land[idx] = 0
            sz = Int64(0)
            left = j; right = j; top = i; bottom = i; axis = 0
            while !isempty(stack)
                cur = pop!(stack)
                # decode
                col = (cur - 1) ÷ NROWS_HALF
                row = (cur - 1) % NROWS_HALF
                sz += 1
                if col < left; left = col; end
                if col > right; right = col; end
                if row < top; top = row; end
                if row > bottom; bottom = row; end
                if row == 10240; axis += 1; end
                # neighbours: up/down (index +/-1), left/right (index +/- NROWS_HALF)
                if row > 0 && land[cur - 1] != 0
                    land[cur - 1] = 0
                    push!(stack, cur - 1)
                end
                if row < NROWS_HALF - 1 && land[cur + 1] != 0
                    land[cur + 1] = 0
                    push!(stack, cur + 1)
                end
                if col > 0 && land[cur - NROWS_HALF] != 0
                    land[cur - NROWS_HALF] = 0
                    push!(stack, cur - NROWS_HALF)
                end
                if col < NCOLS - 1 && land[cur + NROWS_HALF] != 0
                    land[cur + NROWS_HALF] = 0
                    push!(stack, cur + NROWS_HALF)
                end
            end
            push!(islands, HalfIsland(sz, left, right, top, bottom, axis))
        end
    end
    return islands
end

struct FullIsland
    size::Int64
    left::Int
    right::Int
    top::Int
    bottom::Int
end

function main()
    land_half, water_half = compute_land()
    half_land = count(==(1), land_half)
    # Axis row (i = 10240): land count and water sum, recomputed directly.
    axis_land = 0
    axis_water = Int64(0)
    for j in 0:(NCOLS - 1)
        x = -2.0 + j / 8192.0
        c = escape_count(x, 0.0)
        if c == 0
            axis_land += 1
        else
            axis_water += c
        end
    end
    land_total = 2 * half_land - axis_land
    total_water = 2 * water_half - axis_water

    halves = label_half(land_half)

    full = FullIsland[]
    n_islands = 0
    n_single = 0
    for h in halves
        if h.axis > 0
            sz = 2 * h.size - h.axis
            push!(full, FullIsland(sz, h.left, h.right, h.top, 20480 - h.top))
            n_islands += 1
            if sz == 1; n_single += 1; end
        else
            push!(full, FullIsland(h.size, h.left, h.right, h.top, h.bottom))
            push!(full, FullIsland(h.size, h.left, h.right, 20480 - h.bottom, 20480 - h.top))
            n_islands += 2
            if h.size == 1; n_single += 2; end
        end
    end

    sort!(full, by = x -> (-x.size, x.top, x.left))

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for k in 1:min(200, length(full))
            isl = full[k]
            println(io, "$(isl.size),$(isl.left),$(isl.right),$(isl.top),$(isl.bottom)")
        end
    end

    open("results.json", "w") do io
        println(io, "{\"land\": $(land_total), \"islands\": $(n_islands), \"single\": $(n_single), \"total\": $(total_water)}")
    end
end

main()

# @threads is provided by Base.Threads

# Escape count: 0 means land (no escape in steps 1..1000).
# Iteration order exactly as specified.
function escape_count(x::Float64, y::Float64)
    re = 0.0
    im = 0.0
    for k in 1:1000
        nre = re * re - im * im + x
        nim = 2.0 * re * im + y
        re = nre
        im = nim
        if re * re + im * im > 4.0
            return k
        end
    end
    return 0
end

# Safe interior shortcuts.  A margin of 1e-7 from the boundary is used,
# so points near the boundary fall back to the exact iteration.
# Period-2 bulb: disk centred at -1 with radius 1/4.
function in_period2_bulb(x::Float64, y::Float64)
    dx = x + 1.0
    r = 0.25 - 1e-7
    return dx * dx + y * y < r * r
end

# Main cardioid: there is a fixed point with multiplier lambda, |lambda| < 1,
# iff 1 +/- sqrt(1-4c) has modulus < 1 for one choice of the square root.
function in_main_cardioid(x::Float64, y::Float64)
    # bounding box of the cardioid (x in [-0.75, 0.25], |y| <= 0.55)
    if x < -0.75 || x > 0.25 || y > 0.55 || y < -0.55
        return false
    end
    a = 1.0 - 4.0 * x
    b = -4.0 * y
    r = sqrt(a * a + b * b)
    u = sqrt((r + a) / 2.0)
    v = sqrt((r - a) / 2.0)
    if b < 0.0
        v = -v
    end
    # t = u + i v ; check |1 - t| < 1-1e-7 or |1 + t| < 1-1e-7
    lim = 1.0 - 1e-7
    d1x = 1.0 - u
    d2x = 1.0 + u
    if d1x * d1x + v * v < lim * lim || d2x * d2x + v * v < lim * lim
        return true
    end
    return false
end

function classify(x::Float64, y::Float64)
    if in_period2_bulb(x, y) || in_main_cardioid(x, y)
        return 0
    end
    return escape_count(x, y)
end

# Process one row (0-based i).  Writes land flags (1=land, 0=water) into
# land at positions j+1 + i*Ncols (column-major layout: j fastest).
function process_row!(land::Vector{UInt8}, row_water::Vector{Int64},
                     row_land::Vector{Int64}, i::Int, ncols::Int,
                     denom::Float64, mid::Int)
    y = (mid - i) / denom
    base = i * ncols
    water_sum = Int64(0)
    land_count = Int64(0)
    for j in 0:ncols-1
        x = -2.0 + j / denom
        c = classify(x, y)
        if c == 0
            land[base + j + 1] = 0x01
            land_count += 1
        else
            land[base + j + 1] = 0x00
            water_sum += c
        end
    end
    row_water[i + 1] = water_sum
    row_land[i + 1] = land_count
end

function compute_land(ncols::Int, nrows::Int, denom::Float64)
    mid = div(nrows - 1, 2)  # row of the real axis
    n = ncols * nrows
    land = Vector{UInt8}(undef, n)
    row_water = Vector{Int64}(undef, nrows)
    row_land = Vector{Int64}(undef, nrows)
    Threads.@threads for i in 0:mid
        process_row!(land, row_water, row_land, i, ncols, denom, mid)
    end
    # Mirror rows i > mid: row i has y negated, escape count identical.
    for i in mid+1:nrows-1
        src = mid - (i - mid)  # = nrows-1-i
        src_start = src * ncols + 1
        dst_start = i * ncols + 1
        land[dst_start:dst_start + ncols - 1] = land[src_start:src_start + ncols - 1]
        row_water[i + 1] = row_water[src + 1]
        row_land[i + 1] = row_land[src + 1]
    end
    # row_water / row_land now indexed 1..nrows for all rows
    total_water = sum(row_water[1:nrows])
    total_land = sum(row_land[1:nrows])
    return land, total_land, total_water
end

struct Comp
    size::Int64
    left::Int
    right::Int
    top::Int
    bottom::Int
end

function find_components(land::Vector{UInt8}, ncols::Int, nrows::Int)
    comps = Vector{Comp}()
    stack = Vector{Int32}()
    empty!(stack)
    # land values: 0x00 water, 0x01 land unvisited, 0x02 land visited
    for i in 0:nrows-1
        base = i * ncols
        for j in 0:ncols-1
            idx = base + j + 1
            if land[idx] == 0x01
                # BFS / DFS from this seed
                empty!(stack)
                push!(stack, Int32(idx))
                land[idx] = 0x02
                sz = Int64(0)
                left = j; right = j; top = i; bottom = i
                while !isempty(stack)
                    cur = pop!(stack)
                    ci = div(cur - 1, ncols)
                    cj = (cur - 1) - ci * ncols
                    sz += 1
                    if cj < left; left = cj; end
                    if cj > right; right = cj; end
                    if ci < top; top = ci; end
                    if ci > bottom; bottom = ci; end
                    # left neighbour
                    if cj > 0
                        nb = cur - 1
                        if land[nb] == 0x01
                            land[nb] = 0x02; push!(stack, Int32(nb))
                        end
                    end
                    # right neighbour
                    if cj < ncols - 1
                        nb = cur + 1
                        if land[nb] == 0x01
                            land[nb] = 0x02; push!(stack, Int32(nb))
                        end
                    end
                    # row above
                    if ci > 0
                        nb = cur - ncols
                        if land[nb] == 0x01
                            land[nb] = 0x02; push!(stack, Int32(nb))
                        end
                    end
                    # row below
                    if ci < nrows - 1
                        nb = cur + ncols
                        if land[nb] == 0x01
                            land[nb] = 0x02; push!(stack, Int32(nb))
                        end
                    end
                end
                push!(comps, Comp(sz, left, right, top, bottom))
            end
        end
    end
    return comps
end

function main()
    ncols = 20480
    nrows = 20481
    land, total_land, total_water = compute_land(ncols, nrows, 8192.0)
    comps = find_components(land, ncols, nrows)
    # stable sort: size desc, then top asc, then left asc
    sort!(comps, alg = Base.Sort.MergeSort, lt = function(a, b)
        if a.size != b.size; return a.size > b.size; end
        if a.top != b.top; return a.top < b.top; end
        return a.left < b.left
    end)
    single = count(c -> c.size == 1, comps)
    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for c in comps[1:min(200, length(comps))]
            println(io, c.size, ",", c.left, ",", c.right, ",", c.top, ",", c.bottom)
        end
    end
    json = "{\"land\": " * string(total_land) *
           ", \"islands\": " * string(length(comps)) *
           ", \"single\": " * string(single) *
           ", \"total\": " * string(total_water) * "}"
    write("results.json", json)
    println(json)
    println("components: ", length(comps))
end

if !(haskey(ENV, "ISLANDS_TEST"))
    main()
end

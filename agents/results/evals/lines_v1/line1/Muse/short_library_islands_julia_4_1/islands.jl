using Base.Threads

const NCOLS = 20480
const NROWS_HALF = 10241          # rows 0..10240 (y >= 0)
const ROW_MID = 10240             # 0-based row of the real axis
const MAXITER = 1000

# Return 0 for land, otherwise the first step (1..1000) with |z| > 2.
@inline function escape_count(x::Float64, y::Float64)::Int
    # Step 1 gives z = c; |c| > 2 escapes immediately.
    if x * x + y * y > 4.0
        return 1
    end
    # Strictly inside the main cardioid: guaranteed land.
    # q*(q + (x-1/4)) < y^2/4  (strict, so boundary points are iterated).
    dx = x - 0.25
    q = dx * dx + y * y
    if q * (q + dx) < 0.25 * y * y
        return 0
    end
    # Strictly inside the period-2 bulb (centre -1, radius 1/4).
    bx = x + 1.0
    if bx * bx + y * y < 0.0625
        return 0
    end
    re = 0.0
    im = 0.0
    for k in 1:MAXITER
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        if new_re * new_re + new_im * new_im > 4.0
            return k
        end
        re = new_re
        im = new_im
    end
    return 0
end

# Fill one column (all half-rows) of the land array and return
# (water contribution to the full grid, land count in the half column).
function compute_column!(land::Array{Bool, 2}, j0::Int)
    x = -2.0 + j0 / 8192.0
    water_half = Int64(0)   # sum of escape counts over y > 0 rows
    water_mid = Int64(0)    # escape count of the middle row, if water
    land_half = Int64(0)
    for i0 in 0:NROWS_HALF-1
        y = (10240 - i0) / 8192.0
        c = escape_count(x, y)
        land[i0 + 1, j0 + 1] = c == 0
        if c == 0
            land_half += 1
        elseif i0 == ROW_MID
            water_mid = c
        else
            water_half += c
        end
    end
    # Full grid: every y > 0 row occurs twice (y and -y, same escape count).
    return (2 * water_half + water_mid, land_half)
end

function main()
    land = Array{Bool, 2}(undef, NROWS_HALF, NCOLS)
    contrib = Vector{Int64}(undef, NCOLS)
    land_counts = Vector{Int64}(undef, NCOLS)

    Threads.@threads for j0 in 0:NCOLS-1
        w, l = compute_column!(land, j0)
        contrib[j0 + 1] = w
        land_counts[j0 + 1] = l
    end

    water_total = sum(contrib)
    land_half_total = sum(land_counts)
    mid_land = Int64(0)
    for j0 in 0:NCOLS-1
        if land[ROW_MID + 1, j0 + 1]
            mid_land += 1
        end
    end
    land_full = 2 * land_half_total - mid_land

    # --- Components of the half grid (4-neighbourhood) ---
    # Flood fill, clearing visited land cells in `land` itself.
    stack = Vector{Int32}()
    resize!(stack, 1 << 16)
    half_comps = Vector{NTuple{5,Int64}}()   # size, left, right, top, bottom
    mid_counts = Vector{Int64}()

    for j0 in 0:NCOLS-1
        for i0 in 0:NROWS_HALF-1
            if !land[i0 + 1, j0 + 1]
                continue
            end
            empty!(stack)
            push!(stack, Int32(i0 + j0 * NROWS_HALF))
            land[i0 + 1, j0 + 1] = false
            sz = Int64(0)
            left = j0; right = j0; top = i0; bottom = i0
            mc = Int64(i0 == ROW_MID ? 1 : 0)
            while !isempty(stack)
                idx = pop!(stack)
                i = Int(idx % NROWS_HALF)
                j = Int(idx ÷ NROWS_HALF)
                sz += 1
                if i < top; top = i; end
                if i > bottom; bottom = i; end
                if j < left; left = j; end
                if j > right; right = j; end
                if i > 0 && land[i, j + 1]
                    land[i, j + 1] = false
                    push!(stack, Int32(idx - 1))
                    if i - 1 == ROW_MID; mc += 1; end
                end
                if i < NROWS_HALF - 1 && land[i + 2, j + 1]
                    land[i + 2, j + 1] = false
                    push!(stack, Int32(idx + 1))
                    if i + 1 == ROW_MID; mc += 1; end
                end
                if j > 0 && land[i + 1, j]
                    land[i + 1, j] = false
                    push!(stack, Int32(idx - NROWS_HALF))
                    if i == ROW_MID; mc += 1; end
                end
                if j < NCOLS - 1 && land[i + 1, j + 2]
                    land[i + 1, j + 2] = false
                    push!(stack, Int32(idx + NROWS_HALF))
                    if i == ROW_MID; mc += 1; end
                end
            end
            push!(half_comps, (sz, left, right, top, bottom))
            push!(mid_counts, mc)
        end
    end

    # --- Expand half components to full-grid islands ---
    # The full grid is two copies of the half grid glued along the middle row.
    # A half component touching the middle row becomes one island of size
    # 2*sz - mc, spanning rows top .. 20480-top. Otherwise it gives two
    # mirror islands of size sz.
    islands = Vector{NTuple{5,Int64}}()   # size, left, right, top, bottom
    for (ci, comp) in enumerate(half_comps)
        sz, left, right, top, bottom = comp
        mc = mid_counts[ci]
        if mc > 0
            push!(islands, (2 * sz - mc, left, right, top, 20480 - top))
        else
            push!(islands, (sz, left, right, top, bottom))
            push!(islands, (sz, left, right, 20480 - bottom, 20480 - top))
        end
    end

    single = count(c -> c[1] == 1, islands)
    sort!(islands, by = c -> (-c[1], c[4], c[2]))

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for c in islands[1:min(200, length(islands))]
            println(io, "$(c[1]),$(c[2]),$(c[3]),$(c[4]),$(c[5])")
        end
    end

    open("results.json", "w") do io
        println(io, "{\"land\": $(land_full), \"islands\": $(length(islands)), \"single\": $(single), \"total\": $(water_total)}")
    end
end

main()

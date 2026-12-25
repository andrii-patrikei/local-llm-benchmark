using Printf

const MAXITER = 1000
const XMIN = -2.0
const XMAX = 0.5          # -2 + 2.5
const YTOP = 1.25
const RANGE = 2.5

# Coordinates (0-based i,j as in the task, converted to 1-based Julia indices)
function coord_x(j0::Int, ncols::Int)
    return XMIN + RANGE * j0 / (ncols - 1)
end

function coord_y(i0::Int, nrows::Int)
    return YTOP - RANGE * i0 / (nrows - 1)
end

# Simple version: plain scalar loops.
function escape_count_simple(x::Float64, y::Float64, maxiter::Int=MAXITER)
    zr = 0.0
    zi = 0.0
    for n in 1:maxiter
        nr = zr * zr - zi * zi + x
        ni = 2.0 * zr * zi + y
        zr = nr
        zi = ni
        if zr * zr + zi * zi > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

function compute_simple(nrows::Int, ncols::Int)
    out = Matrix{UInt16}(undef, nrows, ncols)
    for i in 1:nrows
        y = coord_y(i - 1, nrows)
        for j in 1:ncols
            x = coord_x(j - 1, ncols)
            out[i, j] = escape_count_simple(x, y)
        end
    end
    return out
end

# Fast version: one row at a time, vectorised over columns with
# compiled loops. Active columns are updated each iteration.
function compute_row_fast!(counts::Vector{UInt16}, zr::Vector{Float64},
                          zi::Vector{Float64}, active::Vector{Bool},
                          xs::Vector{Float64}, y::Float64)
    ncols = length(xs)
    fill!(zr, 0.0)
    fill!(zi, 0.0)
    fill!(active, true)
    fill!(counts, UInt16(0))
    for n in 1:MAXITER
        any_active = false
        for j in 1:ncols
            if active[j]
                zrj = zr[j]
                zij = zi[j]
                nr = zrj * zrj - zij * zij + xs[j]
                ni = 2.0 * zrj * zij + y
                zr[j] = nr
                zi[j] = ni
                if nr * nr + ni * ni > 4.0
                    counts[j] = UInt16(n)
                    active[j] = false
                else
                    any_active = true
                end
            end
        end
        if !any_active
            break
        end
    end
    return counts
end

# Compute a whole grid (used for the small test) with the fast row kernel.
# Threads are used over rows when there are enough rows.
function compute_fast(nrows::Int, ncols::Int)
    xs = [coord_x(j - 1, ncols) for j in 1:ncols]
    out = Matrix{UInt16}(undef, nrows, ncols)
    if nrows == 1 || Threads.nthreads() == 1
        for i in 1:nrows
            row = Vector{UInt16}(undef, ncols)
            compute_row_fast!(row, Vector{Float64}(undef, ncols),
                              Vector{Float64}(undef, ncols),
                              Vector{Bool}(undef, ncols), xs,
                              coord_y(i - 1, nrows))
            out[i, :] = row
        end
    else
        Threads.@threads for i in 1:nrows
            row = Vector{UInt16}(undef, ncols)
            compute_row_fast!(row, Vector{Float64}(undef, ncols),
                              Vector{Float64}(undef, ncols),
                              Vector{Bool}(undef, ncols), xs,
                              coord_y(i - 1, nrows))
            out[i, :] = row
        end
    end
    return out
end

# Order test on a 3 x 4 pattern: Julia arrays are column-major in memory,
# but indexing out[i,j] is row i, column j. Row-major output must
# iterate i (rows) outer, j (columns) inner.
function test_pattern_order()
    pat = Matrix{UInt16}(undef, 3, 4)
    for i in 0:2, j in 0:3
        pat[i + 1, j + 1] = UInt16(i * 10 + j)
    end
    expected = UInt16[0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23]
    got = UInt16[]
    for i in 1:3
        for j in 1:4
            push!(got, pat[i, j])
        end
    end
    @assert got == expected "row-major order test failed"
    println("pattern order test (3x4): OK")
    return true
end

function test_small_grid()
    test_pattern_order()
    a = compute_simple(60, 60)
    b = compute_fast(60, 60)
    @assert size(a) == (60, 60) && size(b) == (60, 60)
    @assert a == b "simple and fast differ on 60x60"
    println("small grid 60x60: simple == fast OK")
    return true
end

# Full grid in blocks of rows. Never holds a 2000x2000 float/complex array.
# Writes counts.bin row by row (row 0 first) and returns (zero_count, seconds).
function compute_full_and_write(nrows::Int=2000, ncols::Int=2000,
                               block_rows::Int=25)
    xs = [coord_x(j - 1, ncols) for j in 1:ncols]
    zero_count = 0
    t0 = time()
    open("counts.bin", "w") do io
        for block_start in 1:block_rows:nrows
            block_end = min(block_start + block_rows - 1, nrows)
            nblock = block_end - block_start + 1
            block = Matrix{UInt16}(undef, nblock, ncols)
            Threads.@threads for r in 1:nblock
                row = Vector{UInt16}(undef, ncols)
                compute_row_fast!(row, Vector{Float64}(undef, ncols),
                                  Vector{Float64}(undef, ncols),
                                  Vector{Bool}(undef, ncols), xs,
                                  coord_y(block_start + r - 2, nrows))
                block[r, :] = row
            end
            # Write row by row (explicit row-major order).
            for r in 1:nblock
                rowvec = Vector{UInt16}(undef, ncols)
                for j in 1:ncols
                    rowvec[j] = block[r, j]
                    if block[r, j] == 0
                        zero_count += 1
                    end
                end
                write(io, rowvec)
            end
        end
    end
    seconds = time() - t0
    return zero_count, seconds
end

function main()
    test_small_grid()
    zero_count, seconds = compute_full_and_write()
    area = (zero_count / (2000 * 2000)) * 6.25
    println("area = $area, seconds = $seconds, zero_count = $zero_count")
    @assert 1.50 <= area <= 1.52 "area out of expected range"
    open("results.json", "w") do io
        write(io, "{\"area\": $(repr(area)), \"seconds\": $(repr(seconds))}")
    end
    return nothing
end

main()

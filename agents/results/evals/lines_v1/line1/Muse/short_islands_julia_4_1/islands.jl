using Printf

const W = 20480
const ROWS = 20481
const TOP_ROWS = 10241
const WORDS_PER_ROW = W ÷ 64  # 320

# Return escape step (1..1000) or 0 for land.
# Uses analytic interior tests with a safety margin, so points near
# the boundary are always checked by iteration.
function escape_count(x::Float64, y::Float64)::Int
    # Main cardioid (strict, with margin).
    q = (x - 0.25) * (x - 0.25) + y * y
    if q * (q + x - 0.25) - 0.25 * y * y < -1e-9
        return 0
    end
    # Period-2 bulb centred at -1, radius 1/4 (strict, with margin).
    dx = x + 1.0
    if dx * dx + y * y < 0.0625 - 1e-10
        return 0
    end

    re = 0.0
    im = 0.0
    for step in 1:1000
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        if new_re * new_re + new_im * new_im > 4.0
            return step
        end
        re = new_re
        im = new_im
    end
    return 0
end

# Compute one top-half row into topmask at offset (i0-1)*WORDS_PER_ROW.
# Returns water-count sum for the row.
function compute_row!(topmask::Vector{UInt64}, i0::Int)::Int
    i = i0 - 1  # 0-based row
    y = (10240 - i) / 8192.0
    base = (i0 - 1) * WORDS_PER_ROW
    total = 0
    for w in 1:WORDS_PER_ROW
        word = UInt64(0)
        j0 = (w - 1) * 64
        @inbounds topmask[base + w] = word  # placeholder, filled below
        for b in 0:63
            j = j0 + b
            x = -2.0 + j / 8192.0
            cnt = escape_count(x, y)
            if cnt == 0
                word |= UInt64(1) << b
            else
                total += cnt
            end
        end
        @inbounds topmask[base + w] = word
    end
    return total
end

function main()
    topmask = Vector{UInt64}(undef, TOP_ROWS * WORDS_PER_ROW)
    row_sums = Vector{Int64}(undef, TOP_ROWS)

    Threads.@threads for i0 in 1:TOP_ROWS
        @inbounds row_sums[i0] = compute_row!(topmask, i0)
    end

    # Build full mask by mirroring rows about the real axis (row 10240).
    fullmask = Vector{UInt64}(undef, ROWS * WORDS_PER_ROW)
    land = 0
    for i in 0:ROWS-1
        src = i <= 10240 ? i : 20480 - i
        dst_base = i * WORDS_PER_ROW + 1
        src_base = src * WORDS_PER_ROW + 1
        for w in 1:WORDS_PER_ROW
            @inbounds v = fullmask[dst_base + w - 1] = topmask[src_base + w - 1]
            land += count_ones(v)
        end
    end

    # Water total: top half counts twice, minus the real-axis row (counted twice).
    total = 2 * sum(row_sums) - row_sums[10241]

    # Label connected components (4-neighbourhood) with a stack-based flood fill.
    visited = zeros(UInt64, ROWS * WORDS_PER_ROW)
    stack = Int32[]

    comp_size = Int32[]
    comp_left = Int32[]
    comp_right = Int32[]
    comp_top = Int32[]
    comp_bottom = Int32[]
    islands = 0
    single = 0

    for i in 0:ROWS-1
        row_base = i * WORDS_PER_ROW
        for j in 0:W-1
            widx = row_base + (j ÷ 64) + 1  # 1-based index into visited/fullmask
            bit = UInt64(1) << (j & 63)
            @inbounds if (fullmask[widx] & bit) != 0 && (visited[widx] & bit) == 0
                # Flood fill starting at (i, j).
                @inbounds visited[widx] |= bit
                push!(stack, Int32(i * W + j))
                sz = 0
                left = j
                right = j
                top = i
                bottom = i
                while !isempty(stack)
                    code = pop!(stack)
                    ci = code ÷ W
                    cj = code % W
                    cbit = UInt64(1) << (cj & 63)
                    sz += 1
                    if cj < left; left = cj; end
                    if cj > right; right = cj; end
                    if ci < top; top = ci; end
                    if ci > bottom; bottom = ci; end

                    # Neighbours: up, down, left, right.
                    if ci > 0
                        ni = ci - 1
                        @inbounds nw = visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1]
                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & cbit) != 0 && (nw & cbit) == 0
                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= cbit
                            push!(stack, Int32(ni * W + cj))
                        end
                    end
                    if ci < ROWS - 1
                        ni = ci + 1
                        @inbounds nw = visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1]
                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & cbit) != 0 && (nw & cbit) == 0
                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= cbit
                            push!(stack, Int32(ni * W + cj))
                        end
                    end
                    if cj > 0
                        nj = cj - 1
                        @inbounds nw = visited[ci * WORDS_PER_ROW + (nj ÷ 64) + 1]
                        nbit = UInt64(1) << (nj & 63)
                        if (fullmask[ci * WORDS_PER_ROW + (nj ÷ 64) + 1] & nbit) != 0 && (nw & nbit) == 0
                            @inbounds visited[ci * WORDS_PER_ROW + (nj ÷ 64) + 1] |= nbit
                            push!(stack, Int32(ci * W + nj))
                        end
                    end
                    if cj < W - 1
                        nj = cj + 1
                        @inbounds nw = visited[ci * WORDS_PER_ROW + (nj ÷ 64) + 1]
                        nbit = UInt64(1) << (nj & 63)
                        if (fullmask[ci * WORDS_PER_ROW + (nj ÷ 64) + 1] & nbit) != 0 && (nw & nbit) == 0
                            @inbounds visited[ci * WORDS_PER_ROW + (nj ÷ 64) + 1] |= nbit
                            push!(stack, Int32(ci * W + nj))
                        end
                    end
                end
                islands += 1
                if sz == 1
                    single += 1
                end
                push!(comp_size, sz)
                push!(comp_left, left)
                push!(comp_right, right)
                push!(comp_top, top)
                push!(comp_bottom, bottom)
            end
        end
    end

    # Sort by size descending, then top ascending, then left ascending.
    order = sortperm(collect(1:length(comp_size)); by = k ->
        (-comp_size[k], comp_top[k], comp_left[k]))
    ntop = min(200, length(order))

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for idx in 1:ntop
            k = order[idx]
            @printf(io, "%d,%d,%d,%d,%d\n", comp_size[k], comp_left[k], comp_right[k], comp_top[k], comp_bottom[k])
        end
    end

    open("results.json", "w") do io
        @printf(io, "{\"land\": %d, \"islands\": %d, \"single\": %d, \"total\": %d}\n", land, islands, single, total)
    end
end

main()

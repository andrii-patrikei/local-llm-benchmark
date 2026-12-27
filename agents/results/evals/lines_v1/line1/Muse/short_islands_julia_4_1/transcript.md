# The task

# The task that he got

Count the islands in a very large picture of the Mandelbrot set in Julia. It has 419 million points.

Your file: islands.jl

islands.jl does this:
1. The grid has 20480 columns and 20481 rows. Column j (0 to 20479) lies at x = -2 + j / 8192, row i (0 to 20480) at y = (10240 - i) / 8192. These numbers are exact in double precision, and row 10240 is the real axis.
2. For every point: z starts at 0, and every step is z = z * z + c with c = x + y * i. The count is the number of the first step after which |z| > 2. After step 1, z is c. If that does not happen in the steps 1 to 1000, the point is land. All other points are water.
3. Work in double precision and exactly in this order: new_re = re * re - im * im + x and new_im = 2 * re * im + y (both from the old re and the old im), and |z| > 2 means new_re * new_re + new_im * new_im > 4. You may leave out the steps of a point if you know for sure what comes out.
4. Two land points are neighbours if they lie directly side by side in a row or directly one above the other in a column. Diagonal does not count. An island is all the land that hangs together over neighbours. A land point without neighbours is an island too.
5. Write these files:
   - islands.csv: header size,left,right,top,bottom, then the 200 largest islands, the largest first. size is the number of points, left and right are the smallest and the largest column, top and bottom the smallest and the largest row of the island. Among islands of the same size the one with the smaller top comes first, then the one with the smaller left
   - results.json: {"land": the number of land points, "islands": the number of islands, "single": the number of islands with only one point, "total": the sum of the counts of all water points}

All numbers have to be exactly right, every time the program runs.

Julia: only the standard library. Put the loops into functions. Julia stores arrays column by column, so test the order of rows and columns on a small pattern first (3 x 4).

There is no picture to hand in, only islands.jl. The test puts it into an empty folder and runs exactly this, twice. Every line may take 120 seconds and use 1 GB of memory and 4 threads:
  julia -t 4 islands.jl
Then it compares every number in the files that the program has written with the right answer.


# The file that he has handed in

## islands.jl

````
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
                    sz += 1
                    if cj < left; left = cj; end
                    if cj > right; right = cj; end
                    if ci < top; top = ci; end
                    if ci > bottom; bottom = ci; end

                    # Neighbours: up, down, left, right.
                    if ci > 0
                        ni = ci - 1
                        @inbounds nw = visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1]
                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & bit) != 0 && (nw & bit) == 0
                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= bit
                            push!(stack, Int32(ni * W + cj))
                        end
                    end
                    if ci < ROWS - 1
                        ni = ci + 1
                        @inbounds nw = visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1]
                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & bit) != 0 && (nw & bit) == 0
                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= bit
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
````

# What a comparison with other programs says

His results.json has {"land": 101360463, "islands": 95361, "single": 56583, "total": 2495175758}, but 16 other programs of this task agree on {"land": 101360463, "islands": 55641, "single": 43566, "total": 2495175758}. The majority is usually right, but not always: work it out yourself. Do not write their numbers into his program.

# The work

_Turn 1: 121 tokens, 5.11 s, context 4378_

Checking the island count against an independent implementation — first inspecting the submitted code and grid logic.

## run ls -l; cat islands.jl | head -n 200; ls -l *.json *.csv 2>/dev/null; cat results.json 2>/dev/null; head islands.csv 2>/dev/null

```
exit code: 1   time: 0.01 s
--- stdout ---
total 8
-rw-rw-r-- 1 amtii amtii 6779 Dec 26 20:07 islands.jl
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
  
... [2826 characters cut] ...
 * WORDS_PER_ROW + (cj ÷ 64) + 1]
                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & bit) != 0 && (nw & bit) == 0
                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= bit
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

```

_Turn 2: 646 tokens, 13.02 s, context 6312_

Land and water totals match, but the flood-fill reuses the seed column's bit for other columns — that splits islands. Patching that neighbour check now.

## edit_file islands.jl

old:
````
                    ci = code ÷ W
                    cj = code % W
                    sz += 1
````

new:
````
                    ci = code ÷ W
                    cj = code % W
                    cbit = UInt64(1) << (cj & 63)
                    sz += 1
````

```
islands.jl: changed.
```

_Turn 3: 591 tokens, 2.51 s, context 6929_

## edit_file islands.jl

old:
````
                    if ci > 0
                        ni = ci - 1
                        @inbounds nw = visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1]
                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & bit) != 0 && (nw & bit) == 0
                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= bit
````

new:
````
                    if ci > 0
                        ni = ci - 1
                        @inbounds nw = visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1]
                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & cbit) != 0 && (nw & cbit) == 0
                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= cbit
````

```
islands.jl: changed.
```

## edit_file islands.jl

old:
````
                    if ci < ROWS - 1
                        ni = ci + 1
                        @inbounds nw = visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1]
                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & bit) != 0 && (nw & bit) == 0
                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= bit
````

new:
````
                    if ci < ROWS - 1
                        ni = ci + 1
                        @inbounds nw = visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1]
                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & cbit) != 0 && (nw & cbit) == 0
                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= cbit
````

```
islands.jl: changed.
```

_Turn 4: 66 tokens, 0.52 s, context 7045_

## run grep -n "bit" islands.jl; julia --version

```
exit code: 0   time: 0.01 s
--- stdout ---
103:            bit = UInt64(1) << (j & 63)
104:            @inbounds if (fullmask[widx] & bit) != 0 && (visited[widx] & bit) == 0
106:                @inbounds visited[widx] |= bit
117:                    cbit = UInt64(1) << (cj & 63)
128:                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & cbit) != 0 && (nw & cbit) == 0
129:                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= cbit
136:                        if (fullmask[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] & cbit) != 0 && (nw & cbit) == 0
137:                            @inbounds visited[ni * WORDS_PER_ROW + (cj ÷ 64) + 1] |= cbit
144:                        nbit = UInt64(1) << (nj & 63)
145:                        if (fullmask[ci * WORDS_PER_ROW + (nj ÷ 64) + 1] & nbit) != 0 && (nw & nbit) == 0
146:                            @inbounds visited[ci * WORDS_PER_ROW + (nj ÷ 64) + 1] |= nbit
153:                        nbit = UInt64(1) << (nj & 63)
154:                        if (fullmask[ci * WORDS_PER_ROW + (nj ÷ 64) + 1] & nbit) != 0 && (nw & nbit) == 0
155:                            @inbounds visited[ci * WORDS_PER_ROW + (nj ÷ 64) + 1] |= nbit
julia version 1.13.5

```

_Turn 5: 126 tokens, 1.62 s, context 7619_

The vertical neighbours now use the current column's bit. Running the full program to verify the corrected island counts.

## run time timeout 115 julia -t 4 islands.jl; echo exit:$?; cat results.json; head -20 islands.csv; wc -l islands.csv

```
exit code: 0   time: 7.18 s   largest memory: 677 MB
--- stdout ---
exit:0
{"land": 101360463, "islands": 55641, "single": 43566, "total": 2495175758}
size,left,right,top,bottom
101233419,0,19806,2909,17571
6974,15031,15141,1723,1832
6974,15031,15141,18648,18757
2325,19292,19352,4929,5001
2325,19292,19352,15479,15551
1192,16008,16059,2136,2183
1192,16008,16059,18297,18344
930,19992,20034,7152,7197
930,19992,20034,13283,13328
831,6077,6111,7098,7138
831,6077,6111,13342,13382
761,6643,6681,7739,7777
761,6643,6681,12703,12741
679,12026,12064,4749,4785
679,12026,12064,15695,15731
557,15504,15537,2646,2679
557,15504,15537,17801,17834
471,11473,11503,4794,4822
471,11473,11503,15658,15686
201 islands.csv

--- stderr ---

real	0m7.167s
user	0m13.451s
sys	0m0.178s

```

_Turn 6: 171 tokens, 3.32 s, context 8185_

## run julia -t 4 islands.jl; cat results.json; md5sum islands.csv results.json

```
exit code: 0   time: 7.14 s   largest memory: 676 MB
--- stdout ---
{"land": 101360463, "islands": 55641, "single": 43566, "total": 2495175758}
e99ebfb62721e6402014d40140fdd09e  islands.csv
65625bcdd381b344459c37fd8e9ee6c2  results.json

```

_Turn 7: 192 tokens, 2.4 s, context 8493_

## finish wrong

mistakes:
````
Flood-fill bug: for up/down neighbours the code used `bit` from the seed column j instead of the bit for the current column cj, so vertical neighbours were tested/marked in the wrong bit position. This split/missed islands (reported 95361 islands, 56583 singletons). Fixed by computing cbit = 1 << (cj & 63) for each popped cell and using it for up/down checks and marking. After fix, results.json gives land 101360463, islands 55641, single 43566, total 2495175758, and islands.csv has 200 entries.
````

```
Done.
```


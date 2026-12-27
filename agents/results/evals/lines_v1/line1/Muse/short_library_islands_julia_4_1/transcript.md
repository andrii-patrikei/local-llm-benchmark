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
                end
                if j < NCOLS - 1 && land[i + 1, j + 2]
                    land[i + 1, j + 2] = false
                    push!(stack, Int32(idx + NROWS_HALF))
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
````

# What a comparison with other programs says

16 other programs of this task agree with him on the numbers in results.json, but the other files that he writes differ from theirs. The majority is usually right, but not always: work it out yourself. Do not write their numbers into his program.

# The work

_Turn 1: 97 tokens, 3.98 s, context 4098_

Checking your Mandelbrot island program against the spec — first inspecting the submitted files and grid logic.

## run ls -la; wc -l islands.jl; cat islands.jl | head -n 20

```
exit code: 0   time: 0.01 s
--- stdout ---
total 12
drwxrwxr-x 2 amtii amtii 4096 Dec 26 20:07 .
drwx------ 3 amtii amtii   60 Dec 26 20:07 ..
-rw-rw-r-- 1 amtii amtii 5653 Dec 26 20:07 islands.jl
167 islands.jl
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

```

_Turn 2: 2515 tokens, 39.98 s, context 6957_

## run 

command:
````
python3 - << 'PY'
import random, math
def brute(x,y):
    re=im=0.0
    for k in range(1,1001):
        nr=re*re-im*im+x; ni=2*re*im+y
        if nr*nr+ni*ni>4: return k
        re,im=nr,ni
    return 0
def shortcut(x,y):
    if x*x+y*y>4: return 1
    dx=x-0.25; q=dx*dx+y*y
    if q*(q+dx) < 0.25*y*y: return 0
    bx=x+1
    if bx*bx+y*y < 0.0625: return 0
    return None
bad=0
for _ in range(3000):
    x=random.uniform(-2,0.5); y=random.uniform(-1.25,1.25)
    s=shortcut(x,y)
    if s==0 and brute(x,y)!=0:
        print('false land',x,y,brute(x,y)); bad+=1
    if s==1 and brute(x,y)!=1:
        print('false escape',x,y); bad+=1
    if bad>5: break
print('bad',bad)
PY
````

```
exit code: 0   time: 0.07 s
--- stdout ---
bad 0

```

_Turn 3: 559 tokens, 8.67 s, context 7555_

I found a counting flaw for islands touching the real axis — horizontal neighbours on that row aren't tallied. I'll fix that tally.

## edit_file islands.jl

old:
````
                if j > 0 && land[i + 1, j]
                    land[i + 1, j] = false
                    push!(stack, Int32(idx - NROWS_HALF))
                end
                if j < NCOLS - 1 && land[i + 1, j + 2]
                    land[i + 1, j + 2] = false
                    push!(stack, Int32(idx + NROWS_HALF))
                end
````

new:
````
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
````

```
islands.jl: changed.
```

_Turn 4: 153 tokens, 1.95 s, context 7734_

## run time julia -t 4 islands.jl; echo exit:$?; cat results.json; head -20 islands.csv

```
exit code: 0   time: 5.96 s   largest memory: 580 MB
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

--- stderr ---

real	0m5.949s
user	0m12.493s
sys	0m0.122s

```

_Turn 5: 302 tokens, 9.54 s, context 8427_

## run 

command:
````
cp islands.csv a.csv; cp results.json a.json; julia -t 4 islands.jl; diff a.csv islands.csv && diff a.json results.json && echo deterministic; wc -l islands.csv
````

```
exit code: 0   time: 5.98 s   largest memory: 580 MB
--- stdout ---
deterministic
201 islands.csv

```

_Turn 6: 93 tokens, 1.29 s, context 8569_

## run rm -f a.csv a.json islands.csv results.json; ls -la

```
exit code: 0   time: 0.01 s
--- stdout ---
total 12
drwxrwxr-x 2 amtii amtii 4096 Dec 26 20:08 .
drwx------ 3 amtii amtii   60 Dec 26 20:08 ..
-rw-rw-r-- 1 amtii amtii 5753 Dec 26 20:08 islands.jl

```

_Turn 7: 174 tokens, 2.86 s, context 8846_

## finish wrong

mistakes:
````
Middle-row (real axis) count mc was undercounted: in the flood fill, only the initial cell and downward neighbours were checked for being on row 10240, while left/right neighbours on the middle row were pushed without incrementing mc. This made the expanded size 2*sz-mc too large for islands touching the real axis, affecting islands.csv (sizes/sorting) though results.json was unaffected. Fixed by incrementing mc for left and right neighbours when i == ROW_MID. Re-ran julia -t 4 islands.jl twice; output was deterministic.
````

```
Done.
```


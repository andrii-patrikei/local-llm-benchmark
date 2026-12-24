# The land is worked out in bands of rows. Then every run of land in a row is joined with the runs above it that it touches (union-find),
# so only the runs stay in memory, never the whole picture.
const COLS, ROWS, STEPS, BAND = 20480, 20481, 1000, 128

function steps(x, y)
    q = (x - 0.25)^2 + y^2
    (q * (q + x - 0.25) < 0.2499 * y^2 || (x + 1)^2 + y^2 < 0.0624) && return 0        # surely inside the two largest parts
    re = im = 0.0
    for n in 1:STEPS
        re, im = re * re - im * im + x, 2 * re * im + y
        re * re + im * im > 4 && return n
    end
    0
end

function band!(land, first, rows)
    totals = zeros(Int, rows)
    Threads.@threads :dynamic for r in 1:rows
        t = 0
        for j in 0:COLS-1
            n = steps(-2 + j / 8192, (10240 - (first + r - 1)) / 8192)
            land[j+1, r] = n == 0
            t += n
        end
        totals[r] = t
    end
    sum(totals)
end

function root(parent, a)
    while parent[a] != a
        parent[a] = parent[parent[a]]
        a = parent[a]
    end
    a
end

function main()
    land = Matrix{Bool}(undef, COLS, BAND)
    parent, size = Int32[], Int[]
    left, right, top, bottom = Int32[], Int32[], Int32[], Int32[]
    above, total = 1:0, 0                                     # the numbers of the runs in the row above
    from, to = Int32[], Int32[]
    for first in 0:BAND:ROWS-1
        rows = min(BAND, ROWS - first)
        total += band!(land, first, rows)
        for r in 1:rows
            begins = length(parent) + 1
            j = 1
            while j <= COLS
                if land[j, r]
                    a = j
                    while j < COLS && land[j+1, r]
                        j += 1
                    end
                    push!(parent, length(parent) + 1)
                    push!(size, j - a + 1)
                    push!(from, a - 1); push!(to, j - 1)
                    push!(left, a - 1); push!(right, j - 1)
                    push!(top, first + r - 1); push!(bottom, first + r - 1)
                end
                j += 1
            end
            a = Base.first(above)
            for run in begins:length(parent)
                while a <= last(above) && to[a] < from[run]
                    a += 1
                end
                b = a
                while b <= last(above) && from[b] <= to[run]
                    p, q = root(parent, b), root(parent, run)
                    parent[max(p, q)] = min(p, q)
                    b += 1
                end
            end
            above = begins:length(parent)
        end
    end
    for i in eachindex(parent)
        p = root(parent, i)
        p == i && continue
        size[p] += size[i]
        left[p], right[p] = min(left[p], left[i]), max(right[p], right[i])
        top[p], bottom[p] = min(top[p], top[i]), max(bottom[p], bottom[i])
    end
    all = sort!([i for i in eachindex(parent) if parent[i] == i], by=i -> (-size[i], top[i], left[i]))
    open("islands.csv", "w") do f
        println(f, "size,left,right,top,bottom")
        for i in all[1:min(200, end)]
            println(f, join((size[i], left[i], right[i], top[i], bottom[i]), ","))
        end
    end
    open("results.json", "w") do f
        println(f, "{\"land\": ", sum(size[i] for i in all), ", \"islands\": ", length(all), ", \"single\": ", count(i -> size[i] == 1, all), ", \"total\": ", total, "}")
    end
end

main()

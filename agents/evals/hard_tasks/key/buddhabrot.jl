# Three maps of the visits. The starting points are cut into 64 parts, every part has its own maps, and at the end they are added.
const SIZE, STEPS, LIMITS = 400, 5000, (50, 500, 5000)

function part(rows)
    maps, starts = zeros(UInt32, SIZE, SIZE, 3), zeros(Int, 3)
    path = Vector{NTuple{2,Float64}}(undef, STEPS)
    for k in rows, j in 0:2047
        x, y = -2 + (j + 0.5) / 512, (k + 0.5) / 512
        re = im = 0.0
        last = 0
        for n in 1:STEPS
            re, im = re * re - im * im + x, 2 * re * im + y
            path[n] = (re, im)
            if re * re + im * im > 4
                last = n
                break
            end
        end
        last == 0 && continue
        first = last <= LIMITS[1] ? 1 : last <= LIMITS[2] ? 2 : 3
        starts[first:3] .+= 1
        for n in 1:last
            row, col = floor(Int, (path[n][1] + 2) * 128), floor(Int, (path[n][2] + 1.5625) * 128)
            if 0 <= row < SIZE && 0 <= col < SIZE
                for m in first:3
                    maps[col+1, row+1, m] += 1                # columns first: the columns of Julia are the rows of the file
                end
            end
        end
    end
    maps, starts
end

function main()
    tasks = [Threads.@spawn part(k:k+31) for k in -1024:32:1023]
    maps, starts = zeros(UInt32, SIZE, SIZE, 3), zeros(Int, 3)
    for t in tasks
        m, s = fetch(t)
        maps .+= m
        starts .+= s
    end
    open(f -> write(f, htol.(maps)), "maps.bin", "w")
    list(f) = "[" * join([f(view(maps, :, :, m)) for m in 1:3], ", ") * "]"
    open("results.json", "w") do f
        println(f, "{\"starts\": [", join(starts, ", "), "], \"visits\": ", list(m -> sum(Int, m)), ", \"largest\": ", list(m -> Int(maximum(m))), "}")
    end
end

main()

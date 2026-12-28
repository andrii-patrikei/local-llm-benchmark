const PRECISION = 512
const COLS = 240
const ROWS = 160
const MAXITER = 5000

function escape_count(c_re::BigFloat, c_im::BigFloat)::UInt16
    z_re = BigFloat(0)
    z_im = BigFloat(0)
    for step in 1:MAXITER
        new_re = z_re * z_re - z_im * z_im + c_re
        new_im = 2 * z_re * z_im + c_im
        z_re = new_re
        z_im = new_im
        if z_re * z_re + z_im * z_im > BigFloat(4)
            return UInt16(step)
        end
    end
    return UInt16(0)
end

function compute_counts(cx::BigFloat, cy::BigFloat, s::BigFloat)::Matrix{UInt16}
    counts = Matrix{UInt16}(undef, ROWS, COLS)  # counts[row+1, col+1]
    # Parallel over columns; each column is independent.
    Threads.@threads for j in 0:(COLS - 1)
        c_re = cx + BigFloat(j - 120) * s
        for i in 0:(ROWS - 1)
            c_im = cy + BigFloat(80 - i) * s
            counts[i + 1, j + 1] = escape_count(c_re, c_im)
        end
    end
    return counts
end

function write_counts(counts::Matrix{UInt16})
    open("counts.bin", "w") do io
        # Row after row from row 0, every row from column 0.
        for i in 1:ROWS
            for j in 1:COLS
                write(io, counts[i, j])
            end
        end
    end
end

function main()
    setprecision(BigFloat, PRECISION)
    lines = readlines("centre.txt")
    cx = parse(BigFloat, split(lines[1], " ")[2])
    cy = parse(BigFloat, split(lines[2], " ")[2])
    s = BigFloat(3) * BigFloat(10)^(-52)
    counts = compute_counts(cx, cy, s)
    write_counts(counts)
    inside = count(==(UInt16(0)), counts)
    nonzero = filter(!=(UInt16(0)), counts)
    smallest = isempty(nonzero) ? 0 : minimum(nonzero)
    total = sum(Int64, counts)
    open("results.json", "w") do io
        write(io, "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}")
    end
end

main()

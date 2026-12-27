using Base.Threads

# Escape count for one point c = cx + i*cy.
# z starts at 0; each step is z = z*z + c. Return the first step
# number (1..5000) after which |z| > 2, or 0 if that never happens.
function escape_count(cx::BigFloat, cy::BigFloat)::UInt16
    zr = BigFloat(0)
    zi = BigFloat(0)
    for k in 1:5000
        zr2 = zr * zr
        zi2 = zi * zi
        zr_new = zr2 - zi2 + cx
        zi_new = 2 * zr * zi + cy
        if zr_new * zr_new + zi_new * zi_new > 4
            return UInt16(k)
        end
        zr = zr_new
        zi = zi_new
    end
    return UInt16(0)
end

# Compute the whole 160 x 240 grid. counts[i+1, j+1] is row i, column j.
# Row i, column j uses c = (x + (j-120)*s) + i*(y + (80-i)*s).
function compute_counts(cx0::BigFloat, cy0::BigFloat, s::BigFloat)
    counts = Array{UInt16}(undef, 160, 240)
    @threads for i in 0:159
        for j in 0:239
            cx = cx0 + (j - 120) * s
            cy = cy0 + (80 - i) * s
            counts[i + 1, j + 1] = escape_count(cx, cy)
        end
    end
    return counts
end

# Write counts.bin row after row from row 0, every row from column 0,
# each count as a little-endian unsigned 16-bit integer.
function write_counts(counts::Array{UInt16,2})
    open("counts.bin", "w") do io
        for i in 1:160
            for j in 1:240
                v = counts[i, j]
                write(io, UInt8(v & 0xFF))
                write(io, UInt8(v >> 8))
            end
        end
    end
end

# Write results.json with inside / smallest / total.
function write_results(counts::Array{UInt16,2})
    inside = 0
    smallest = 0
    total = 0
    for v in counts
        total += Int(v)
        if v == 0
            inside += 1
        elseif smallest == 0 || Int(v) < smallest
            smallest = Int(v)
        end
    end
    text = "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}"
    open("results.json", "w") do io
        write(io, text)
    end
end

function main()
    setprecision(BigFloat, 512)
    lines = readlines("centre.txt")
    cx0 = parse(BigFloat, split(lines[1])[2])
    cy0 = parse(BigFloat, split(lines[2])[2])
    s = parse(BigFloat, "3e-52")
    counts = compute_counts(cx0, cy0, s)
    write_counts(counts)
    write_results(counts)
end

main()

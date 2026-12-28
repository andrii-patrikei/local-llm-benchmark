const NCOLS = 240
const NROWS = 160
const MAXN = 5000
const PREC = 1024

# Escape count for one point c = cr + i*ci.
# z starts at 0; each step z = z*z + c.
# Return number of first step after which |z| > 2, or 0 if none in 1..MAXN.
function escape_count(cr::BigFloat, ci::BigFloat)
    zr = zero(cr)
    zi = zero(cr)
    for n in 1:MAXN
        a = zr * zr
        b = zi * zi
        nzr = a - b + cr
        nzi = 2 * zr * zi + ci
        zr = nzr
        zi = nzi
        if zr * zr + zi * zi > 4
            return n
        end
    end
    return 0
end

# Parse a decimal string like "-0.101..." into (mantissa::BigInt, decimal_places::Int)
# such that value = mantissa / 10^decimal_places exactly.
function parse_decimal(s::AbstractString)
    neg = startswith(s, "-")
    t = neg ? s[2:end] : s
    parts = split(t, ".")
    intpart = parts[1]
    fracpart = length(parts) > 1 ? parts[2] : ""
    digits = intpart * fracpart
    mant = BigInt(0)
    for ch in digits
        mant = mant * 10 + BigInt(ch - '0')
    end
    if neg
        mant = -mant
    end
    return mant, length(fracpart)
end

# Format a JSON integer (no extra spaces needed, but keep standard)
function write_results(inside::Int, smallest::Int, total::Int)
    open("results.json", "w") do io
        write(io, "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}")
    end
end

function main()
    prec = PREC
    setprecision(BigFloat, prec)

    lines = readlines("centre.txt")
    # lines: "x ..." and "y ..."
    xs_str = split(lines[1])[2]
    ys_str = split(lines[2])[2]
    xm, xd = parse_decimal(xs_str)
    ym, yd = parse_decimal(ys_str)
    # Task guarantees 60 decimal places; use xd (they should be equal)
    D = xd
    @assert yd == D
    # s = 3e-52 = 3 * 10^(D-52) / 10^D
    scale = BigInt(10)^(D - 52)
    step_num = BigInt(3) * scale

    denom = BigFloat(10)^D  # exact integer at prec >= 256

    counts = Vector{UInt16}(undef, NROWS * NCOLS)

    Threads.@threads for idx in 1:(NROWS * NCOLS)
        setprecision(BigFloat, prec)
        i = div(idx - 1, NCOLS)          # row 0..159
        j = mod(idx - 1, NCOLS)          # column 0..239
        num_x = xm + BigInt(j - 120) * step_num
        num_y = ym + BigInt(80 - i) * step_num
        cr = BigFloat(num_x) / denom
        ci = BigFloat(num_y) / denom
        counts[idx] = UInt16(escape_count(cr, ci))
    end

    # Write counts.bin: row after row from row 0, column 0..239, UInt16 little endian.
    open("counts.bin", "w") do io
        for idx in 1:(NROWS * NCOLS)
            v = counts[idx]
            write(io, UInt8(v & 0xFF))
            write(io, UInt8((v >> 8) & 0xFF))
        end
    end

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
    write_results(inside, smallest, total)
    println("prec=$prec inside=$inside smallest=$smallest total=$total")
end

main()

# Deep zoom into the Mandelbrot set with 256-bit fixed-point integers.
# z and c are sign-magnitude numbers with 5 UInt64 limbs (320 bits),
# scaled by 2^256.  The grid step 3e-52 is about 2^-169, so 256 bits
# resolve the grid with large margin.  Iteration uses exact limb
# multiplication; only the low 256 bits are dropped (error < 1 unit).
# Escape is first screened with a Float64 magnitude (safe margin 0.1);
# near the boundary an exact integer test is used.

const BITS = 256
const NLIMBS = 5
const MAXSTEPS = 5000
const DEN = BigInt(10)^60
const SCALE_BIG = BigInt(1) << BITS
const STEP_UNITS = BigInt(3) * (BigInt(10)^8)  # 3e-52 in units of 1e-60

struct Fixed
    neg::Bool
    mag::NTuple{5,UInt64}
end

const ZERO = Fixed(false, (UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0)))

function parse_decimal_units(s::AbstractString)
    neg = false
    if startswith(s, "-")
        neg = true; s = s[2:end]
    elseif startswith(s, "+")
        s = s[2:end]
    end
    parts = split(s, ".")
    n = parse(BigInt, parts[1]) * DEN + parse(BigInt, parts[2])
    return neg ? -n : n
end

# BigInt (in 1e-60 units) -> Fixed at scale 2^256.
function to_fixed(n::BigInt)
    q, _ = divrem(n * SCALE_BIG, DEN)
    neg = q < 0
    a = neg ? -q : q
    # Extract limbs by repeated division by 2^64.
    mag = zeros(UInt64, 5)
    v = a
    for i in 1:5
        mag[i] = UInt64(v % (BigInt(1) << 64))
        v = v >> 64
    end
    return Fixed(neg, (mag[1], mag[2], mag[3], mag[4], mag[5]))
end

# Product of two 5-limb magnitudes -> 10-limb magnitude (little endian).
function mul_mag(a::NTuple{5,UInt64}, b::NTuple{5,UInt64})
    p = ntuple(10) do _; UInt64(0) end
    # Use a mutable tuple via a small local array; Julia will keep it local.
    arr = zeros(UInt64, 10)
    for i in 1:5
        ai = a[i]
        if ai == 0
            continue
        end
        carry = UInt128(0)
        for j in 1:5
            prod = UInt128(ai) * UInt128(b[j])
            s = UInt128(UInt64(prod & ((UInt128(1) << 64) - 1))) + UInt128(arr[i + j - 1]) + carry
            arr[i + j - 1] = UInt64(s & ((UInt128(1) << 64) - 1))
            carry = (s >> 64) + (prod >> 64)
        end
        pos = i + 5
        while carry > 0
            total = UInt128(arr[pos]) + carry
            arr[pos] = UInt64(total & ((UInt128(1) << 64) - 1))
            carry = total >> 64
            pos += 1
        end
    end
    return (arr[1], arr[2], arr[3], arr[4], arr[5], arr[6], arr[7], arr[8], arr[9], arr[10])
end

function cmp_mag(a::NTuple{5,UInt64}, b::NTuple{5,UInt64})
    for i in 5:-1:1
        if a[i] != b[i]
            return a[i] > b[i] ? 1 : -1
        end
    end
    return 0
end

function sub_mag(a::NTuple{5,UInt64}, b::NTuple{5,UInt64})
    # assumes a >= b
    res = ntuple(5) do _; UInt64(0) end
    arr = zeros(UInt64, 5)
    borrow = Int64(0)
    for i in 1:5
        d = Int128(a[i]) - Int128(b[i]) - Int128(borrow)
        if d < 0
            arr[i] = UInt64(d + (Int128(1) << 64))
            borrow = Int64(1)
        else
            arr[i] = UInt64(d)
            borrow = Int64(0)
        end
    end
    return (arr[1], arr[2], arr[3], arr[4], arr[5])
end

function add_mag(a::NTuple{5,UInt64}, b::NTuple{5,UInt64})
    arr = zeros(UInt64, 5)
    carry = UInt64(0)
    for i in 1:5
        total = UInt128(a[i]) + UInt128(b[i]) + UInt128(carry)
        arr[i] = UInt64(total & ((UInt128(1) << 64) - 1))
        carry = UInt64(total >> 64)
    end
    return (arr[1], arr[2], arr[3], arr[4], arr[5])
end

# Add two signed Fixed values.
function add_signed(x::Fixed, y::Fixed)
    if x.neg == y.neg
        return Fixed(x.neg, add_mag(x.mag, y.mag))
    elseif cmp_mag(x.mag, y.mag) == 0
        return ZERO
    elseif cmp_mag(x.mag, y.mag) > 0
        return Fixed(x.neg, sub_mag(x.mag, y.mag))
    else
        return Fixed(y.neg, sub_mag(y.mag, x.mag))
    end
end

# High part after >>256 of a 10-limb product (limbs 5..9, 1-based).
function high256(p::NTuple{10,UInt64})
    return (p[5], p[6], p[7], p[8], p[9])
end

function escape_exact(x::Fixed, y::Fixed)
    xsq = mul_mag(x.mag, x.mag)
    ysq = mul_mag(y.mag, y.mag)
    # sum of squares, 10 limbs; threshold is 2^514: limb9 (1-based) = 4
    arr = zeros(UInt64, 10)
    carry = UInt64(0)
    for i in 1:10
        total = UInt128(xsq[i]) + UInt128(ysq[i]) + UInt128(carry)
        arr[i] = UInt64(total & ((UInt128(1) << 64) - 1))
        carry = UInt64(total >> 64)
    end
    if arr[10] != 0
        return true
    end
    if arr[9] > UInt64(4)
        return true
    end
    if arr[9] == UInt64(4)
        for i in 1:8
            if arr[i] != 0
                return true
            end
        end
    end
    return false
end

function approx_abs(v::Fixed)
    # |v| in ordinary units, from the top limbs (error < 1e-15 relative)
    return Float64(v.mag[5]) * 2.0^256 + Float64(v.mag[4]) * 2.0^192 +
           Float64(v.mag[3]) * 2.0^128 + Float64(v.mag[2]) * 2.0^64 + Float64(v.mag[1])
end

function escape_count(cx::Fixed, cy::Fixed)
    X = ZERO
    Y = ZERO
    for k in 1:MAXSTEPS
        xsq = mul_mag(X.mag, X.mag)
        ysq = mul_mag(Y.mag, Y.mag)
        # X^2 - Y^2, signed
        if cmp_mag((xsq[1], xsq[2], xsq[3], xsq[4], xsq[5]), (ysq[1], ysq[2], ysq[3], ysq[4], ysq[5])) >= 0
            # need full 10-limb compare for sign of difference
        end
        # Compare full 10-limb products
        diff_neg = false
        cmp = 0
        for i in 10:-1:1
            if xsq[i] != ysq[i]
                cmp = xsq[i] > ysq[i] ? 1 : -1
                break
            end
        end
        if cmp == 0
            Xn = cx
        elseif cmp > 0
            # difference magnitude (10 limbs) then high256
            arr = zeros(UInt64, 10)
            borrow = Int64(0)
            for i in 1:10
                d = Int128(xsq[i]) - Int128(ysq[i]) - Int128(borrow)
                if d < 0
                    arr[i] = UInt64(d + (Int128(1) << 64)); borrow = Int64(1)
                else
                    arr[i] = UInt64(d); borrow = Int64(0)
                end
            end
            Xn = add_signed(Fixed(false, (arr[5], arr[6], arr[7], arr[8], arr[9])), cx)
        else
            arr = zeros(UInt64, 10)
            borrow = Int64(0)
            for i in 1:10
                d = Int128(ysq[i]) - Int128(xsq[i]) - Int128(borrow)
                if d < 0
                    arr[i] = UInt64(d + (Int128(1) << 64)); borrow = Int64(1)
                else
                    arr[i] = UInt64(d); borrow = Int64(0)
                end
            end
            Xn = add_signed(Fixed(true, (arr[5], arr[6], arr[7], arr[8], arr[9])), cx)
        end
        # 2*X*Y
        xy = mul_mag(X.mag, Y.mag)
        # shift left by 1 (10 limbs), then take high256
        arr = zeros(UInt64, 10)
        carry = UInt64(0)
        for i in 1:10
            arr[i] = (xy[i] << 1) | carry
            carry = xy[i] >> 63
        end
        Yn = add_signed(Fixed(X.neg != Y.neg, (arr[5], arr[6], arr[7], arr[8], arr[9])), cy)
        X = Xn
        Y = Yn
        if approx_abs(X) + approx_abs(Y) > 2.0 && (approx_abs(X)^2 + approx_abs(Y)^2 > 3.61)
            if escape_exact(X, Y)
                return k
            end
        end
    end
    return 0
end

function compute_row!(counts, i, Nx, Ny)
    cy = to_fixed(Ny + BigInt(80 - i) * STEP_UNITS)
    for j in 0:239
        cx = to_fixed(Nx + BigInt(j - 120) * STEP_UNITS)
        counts[i + 1, j + 1] = escape_count(cx, cy)
    end
    return counts
end

function main()
    lines = readlines("centre.txt")
    Nx = parse_decimal_units(split(lines[1], " ", limit=2)[2])
    Ny = parse_decimal_units(split(lines[2], " ", limit=2)[2])
    counts = zeros(Int, 160, 240)
    Threads.@threads for i in 0:159
        compute_row!(counts, i, Nx, Ny)
    end
    flat = Vector{UInt16}(undef, 160 * 240)
    idx = 1
    for i in 1:160
        for j in 1:240
            flat[idx] = UInt16(counts[i, j]); idx += 1
        end
    end
    open("counts.bin", "w") do io
        write(io, flat)
    end
    inside = count(==(0), counts)
    nz = filter(x -> x != 0, counts)
    smallest = isempty(nz) ? 0 : minimum(nz)
    total = sum(counts)
    json = "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}"
    write("results.json", json)
    println(json)
end

main()

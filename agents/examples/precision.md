How long does a calculation in chaos stay right?

The map is x(n+1) = 4 * x(n) * (1 - x(n)), for n = 0 to 299.

1. Calculate it with binary numbers of 53, 128 and 256 bits of precision (53 bits is a normal double). For each precision p:
   - x(0) is the number 1/10, rounded once to p bits.
   - Every step is t = 1 - x, then y = 4 * x, then x = y * t. Every one of these three results is rounded to the nearest number with p bits, also t. No part of the calculation may have more or fewer than p bits.
2. The reference is the same calculation with 2048 bits, starting from 1/10 rounded to 2048 bits.
3. The error at step n is |x_p(n) - x_reference(n)|. For each precision find the first n with an error larger than 1e-6.

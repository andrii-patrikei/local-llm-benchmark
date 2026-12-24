Follow the road into chaos with 25 digits in {language}.

Your file: {file}

{file} does this:
1. The map is f(x) = 1 - a * x^4, with x to the power of 4, not of 2, and a > 0. The orbit starts at x0 = 0, then x(k) = f(x(k-1)), so x1 = 1 and x2 = 1 - a.
2. a(n) is the smallest a for which the orbit comes back to 0 for the first time after exactly 2^n steps. So a(1) = 1. Work out a(1) to a(10).
3. delta(n) = (a(n-1) - a(n-2)) / (a(n) - a(n-1)) for n = 3 to 10.
4. For n to infinity both a(n) and delta(n) go to a limit. Work out both limits as well as you can.
5. Write these files:
   - steps.csv: header n,a,delta, then n = 1 to 10. For n = 1 and 2 write 0 as delta. Every a may be off by at most 1e-25, so write 30 decimal places. Every delta may be off by at most 1e-10
   - results.json: {"delta": the limit of delta(n), off by at most 0.0001, "limit": the limit of a(n), off by at most 1e-12}

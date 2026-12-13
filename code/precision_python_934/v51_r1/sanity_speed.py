import timeit, time
# baseline loop overhead
t = timeit.timeit("for _ in range(1000000): pass", number=1)
print(f"empty loop: {t/1e6*1e9:.1f} ns/iter")
# the map loop, independent method (timeit)
t = timeit.timeit("x=0.1\nfor _ in range(1000000): x = 4*x*(1-x)", number=3)
print(f"map loop (timeit): {t/3/1e6*1e9:.1f} ns/step")
# gmpy2 sanity
import gmpy2
gmpy2.set_context(gmpy2.context(precision=128))
t = timeit.timeit("x=gmpy2.mpfr('0.1',128)\nfor _ in range(200000): x = 4*x*(1-x)",
                  setup="import gmpy2; gmpy2.set_context(gmpy2.context(precision=128))", number=3)
print(f"gmpy2 128 (timeit): {t/3/2e5*1e9:.1f} ns/step")

"""Talks to the NVIDIA driver directly, so no CUDA compiler and no extra Python package is needed."""
import array, ctypes as C, os, sys, time
BAND = 64

class Cuda:
    def __init__(self):
        name = os.environ.get("CUDA_LIB") or ("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        self.lib = C.WinDLL(name) if os.name == "nt" else C.CDLL(name)
        self("cuInit", 0)
        n = C.c_int(); self("cuDeviceGetCount", C.byref(n)); self.count = n.value

    def __call__(self, name, *args):
        r = getattr(self.lib, name)(*args)
        if r:
            sys.exit(f"The card says error {r} in {name}. Send me everything you see here, please.")

class Card:
    def __init__(self, cuda, number):
        self.cu = cuda
        d = C.c_int(); cuda("cuDeviceGet", C.byref(d), number)
        b = C.create_string_buffer(100); cuda("cuDeviceGetName", b, 100, d); self.name = b.value.decode()
        self.ctx = C.c_void_p(); cuda("cuCtxCreate_v2", C.byref(self.ctx), 4, d)          # 4: wait without burning a core
        free, total = C.c_size_t(), C.c_size_t(); cuda("cuMemGetInfo_v2", C.byref(free), C.byref(total))
        self.used, self.total = (total.value - free.value) >> 20, total.value >> 20
        self.mod = C.c_void_p()

    def start(self):
        with open("kernels.fatbin", "rb") as f:
            self.code = f.read()
        self.cu("cuModuleLoadData", C.byref(self.mod), self.code)

    def close(self):
        self.cu("cuCtxDestroy_v2", self.ctx)

    def memory(self, size):
        p = C.c_uint64(); self.cu("cuMemAlloc_v2", C.byref(p), C.c_size_t(size)); return p

    def put(self, p, a):
        self.cu("cuMemcpyHtoD_v2", p, C.c_void_p(a.buffer_info()[0]), C.c_size_t(len(a) * a.itemsize))

    def get(self, a, p):
        self.cu("cuMemcpyDtoH_v2", C.c_void_p(a.buffer_info()[0]), p, C.c_size_t(len(a) * a.itemsize))

    def picture(self, name, W, H, before, after, tries=4):
        f = C.c_void_p(); self.cu("cuModuleGetFunction", C.byref(f), self.mod, name.encode())
        times = []
        for i in range(tries):
            t = time.perf_counter()
            for y0 in range(0, H, BAND):
                args = [*before, C.c_int(W), C.c_int(H), C.c_int(y0), *after]
                list_ = (C.c_void_p * len(args))(*[C.cast(C.byref(a), C.c_void_p) for a in args])
                self.cu("cuLaunchKernel", f, (W + 7) // 8, (min(BAND, H - y0) + 7) // 8, 1, 8, 8, 1, 0, None, list_, None)
                self.cu("cuCtxSynchronize")
            times.append(time.perf_counter() - t)
        return sorted(times[1:] or times)[(len(times) - 1) // 2]                      # the first one only wakes the card up

    def test(self, Z, W, H, N, step, cr, ci, parts):
        """Name -> (seconds, steps), and the counts of every point."""
        out, counts, n = {}, {}, W * H
        o, c = self.memory(4 * n), self.memory(4 * n)
        I, F = C.c_int, C.c_double
        for ty, code in (("fp32", "f"), ("fp64", "d")):
            z = array.array(code, Z); zp = self.memory(len(z) * z.itemsize); self.put(zp, z)
            h = array.array("i", bytes(4 * n))
            t = self.picture("direct_" + ty, W, H, [o], [I(N), F(step), F(cr), F(ci)]); self.get(h, o)
            out["direct_" + ty] = t, sum(h); counts["direct_" + ty] = h[:]
            t = self.picture("perturb_" + ty, W, H, [o, zp, I(len(z) // 2)], [I(N), F(step)]); self.get(h, o)
            q = sum(h); out["perturb_" + ty] = t, q; counts["perturb_" + ty] = h[:]
            if not parts:
                self.cu("cuMemFree_v2", zp)
                continue
            self.put(c, h)
            out["nomem_" + ty] = self.picture("replay_" + ty, W, H, [o, c, I(0)], [F(-.1), F(.05)]), q
            even = max(1, round(q / n))
            out["even_" + ty] = self.picture("replay_" + ty, W, H, [o, c, I(even)], [F(-.1), F(.05)]), even * n
            ts = []
            for _ in range(5):
                a = time.perf_counter(); self.get(h, o); ts.append(time.perf_counter() - a)
            out["copy_" + ty] = sorted(ts)[2], 0
            self.cu("cuMemFree_v2", zp)
        self.cu("cuMemFree_v2", o); self.cu("cuMemFree_v2", c)
        return out, counts

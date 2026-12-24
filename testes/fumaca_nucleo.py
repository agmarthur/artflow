"""Teste rápido do núcleo direto pelo .so (poucos segundos, pouca carga)."""
import ctypes, sys, time, subprocess, os
import numpy as np
L = ctypes.CDLL(sys.argv[1]); I, V = ctypes.c_size_t, ctypes.c_void_p; F = ctypes.c_float
def p(a): return a.ctypes.data_as(V)
f = L.af_features(); print("RVV", f & 1, "VLEN", f >> 8)
mask = 0
if f & 1:
    for c in range(os.cpu_count()):
        pid = os.fork()
        if pid == 0: r = L.af_probe_ime(I(c)); os._exit(r if r > 0 else 100)
        st = os.waitpid(pid, 0)[1]
        ok = os.WIFEXITED(st) and os.WEXITSTATUS(st) == c + 1
        print("nucleo", c, "IME ok, rodou no nucleo %d" % (os.WEXITSTATUS(st) - 1) if ok else "sem IME (status %d)" % st)
        mask |= ok << c
L.af_set_ime(mask)
rng = np.random.default_rng(0)
def ig(a, b, e, ta=0, tb=0):
    m, k = a.shape[::-1] if ta else a.shape; n = b.shape[0] if tb else b.shape[1]
    c = np.empty((m, n), np.int32); L.af_igemm(I(m), I(n), I(k), p(a), ta, p(b), tb, p(c), e); return c
def sg(a, b, ta=0, tb=0):
    m, k = a.shape[::-1] if ta else a.shape; n = b.shape[0] if tb else b.shape[1]
    c = np.zeros((m, n), np.float32); L.af_matmul(I(1), I(m), I(n), I(k), p(a), I(0), ta, p(b), I(0), tb, p(c), -1, 0, 0); return c
bad = 0
for m, k, n in [(1, 1, 1), (3, 5, 7), (8, 8, 16), (9, 17, 33), (70, 300, 50), (5, 1100, 130), (200, 64, 200), (1, 600, 600), (130, 9, 515)]:
    a = rng.integers(-128, 128, (m, k), np.int8); b = rng.integers(-128, 128, (k, n), np.int8)
    want = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)
    at, bt = np.ascontiguousarray(a.T), np.ascontiguousarray(b.T)
    for e in (0, 1, 2):
        for ta in (0, 1):
            for tb in (0, 1):
                if not np.array_equal(ig(at if ta else a, bt if tb else b, e, ta, tb), want): bad += 1; print("ERRO int8", m, k, n, "motor", e, ta, tb)
    x, y = rng.standard_normal((m, k), np.float32), rng.standard_normal((k, n), np.float32)
    w = x.astype(np.float64) @ y.astype(np.float64)
    for ta in (0, 1):
        for tb in (0, 1):
            d = np.abs(sg(np.ascontiguousarray(x.T) if ta else x, np.ascontiguousarray(y.T) if tb else y, ta, tb) - w).max()
            if d > 1e-3: bad += 1; print("ERRO f32", m, k, n, ta, tb, d)
print("falhas:", bad)
xs = np.concatenate([np.linspace(-90, 90, 20001), [0, 1e-8, -1e-8]]).astype(np.float32)
from math import erf
ref = {0: lambda x: np.exp(x), 2: np.tanh, 3: lambda x: 1 / (1 + np.exp(-x)), 5: lambda x: x * .5 * (1 + np.array([erf(v / 2**.5) for v in x])), 9: lambda x: np.sqrt(np.abs(x))}
for op, g in ref.items():
    x = xs if op not in (9,) else np.abs(xs)
    o = np.empty_like(x); L.af_unary(op, I(x.size), p(x), p(o), F(0)); 
    with np.errstate(over="ignore"): r = g(x.astype(np.float64))
    with np.errstate(invalid="ignore"): e = np.abs(o - r) / np.maximum(np.abs(r), 1e-6 if op != 5 else 1e-1)
    print("op", op, "erro relativo max", np.nanmax(np.where(np.abs(r) < 3e38, e, 0)))
x = np.geomspace(1e-30, 1e30, 9999).astype(np.float32); o = np.empty_like(x); L.af_unary(1, I(x.size), p(x), p(o), F(0)); print("ln erro abs", np.abs(o - np.log(x.astype(np.float64))).max())
n = 384
if len(sys.argv) > 2: L.af_set_threads(I(int(sys.argv[2])))
a = rng.integers(-127, 128, (n, n), np.int8); x = rng.standard_normal((n, n), np.float32)
for nome, fn in [("f32", lambda: sg(x, x)), ("int8 IME", lambda: ig(a, a, 0)), ("int8 RVV", lambda: ig(a, a, 1)), ("int8 IME+RVV", lambda: ig(a, a, 2)), ("numpy f32", lambda: x @ x)]:
    fn(); t = time.perf_counter(); r = 0
    while time.perf_counter() - t < 0.3: fn(); r += 1
    print(f"{nome:14s} {2 * n**3 * r / (time.perf_counter() - t) / 1e9:8.2f} Gop/s")

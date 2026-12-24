"""Mede a velocidade desta placa em poucos segundos."""
import time
import numpy as np
import artflow as af

def vezes(f, seg=0.3):
    f(); n, t = 0, time.perf_counter()
    while time.perf_counter() - t < seg:
        f(); n += 1
    return (time.perf_counter() - t) / n

print(af.info())
af.afinar()
x = np.random.default_rng(0).standard_normal((1024, 1024), np.float32)
t = af.Tensor(x)
print(f"\n{'1 milhão de valores':22s}{'numpy':>10s}{'ArtFlow':>10s}")
for nome, a, b in [("somar", lambda: x + x, lambda: t + t), ("exp", lambda: np.exp(x), lambda: t.exp()), ("tanh", lambda: np.tanh(x), lambda: t.tanh()),
                   ("softmax", lambda: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(x - x.max(-1, keepdims=True))), lambda: af.functional.softmax(t))]:
    print(f"{nome:22s}{vezes(a) * 1e3:8.1f}ms{vezes(b) * 1e3:8.1f}ms")

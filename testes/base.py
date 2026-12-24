"""Ajuda comum dos testes: uma falha não esconde as outras."""
import os, sys, time, traceback
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import artflow as af

def rodar(escopo, filtro=None):
    ruins, t0 = [], time.time()
    fs = [(k, f) for k, f in escopo.items() if k.startswith("teste_") and callable(f)]
    for k, f in fs:
        af.manual_seed(0)
        try:
            f()
        except Exception:
            ruins.append(k); print("FALHOU", k); traceback.print_exc()
    print(f"{os.path.basename(escopo['__file__'])}: {len(fs) - len(ruins)}/{len(fs)} ok em {time.time() - t0:.1f}s")
    sys.exit(bool(ruins))

def checar(f, *ts, eps=1e-2, tol=2e-2, n=12):
    """Compara o gradiente com diferenças finitas em posições sorteadas."""
    for t in ts: t.requires_grad = True; t.grad = None
    s = f(*ts); peso = np.random.default_rng(1).standard_normal(s.shape).astype(np.float32)
    val = lambda: float((f(*ts).data.astype(np.float64) * peso).sum())
    (s * af.Tensor(peso)).sum().backward()
    g = np.random.default_rng(2)
    for j, t in enumerate(ts):
        assert t.grad is not None, f"entrada {j} sem gradiente"
        assert t.grad.shape == t.shape
        esc = max(np.abs(t.grad.data).max(), 1e-2)
        for i in g.choice(t.data.size, min(n, t.data.size), replace=False):
            p = np.unravel_index(i, t.shape); v = t.data[p]
            t.data[p] = v + eps; a = val(); t.data[p] = v - eps; b = val(); t.data[p] = v
            num = (a - b) / (2 * eps)
            assert abs(num - t.grad.data[p]) < tol * esc + 2e-3, f"entrada {j}{p}: derivada {t.grad.data[p]:.5f}, esperado {num:.5f}"

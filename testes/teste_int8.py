from base import *
from artflow import nucleo as K
import tempfile
def teste_motores_identicos():
    g = np.random.default_rng(0)
    for m, k, n in [(7, 13, 5), (90, 200, 70), (64, 2100, 33)]:
        a, b = g.integers(-128, 128, (m, k), np.int8), g.integers(-128, 128, (k, n), np.int8); w = a.astype(np.int64) @ b.astype(np.int64)
        for mot in (0, 1, 2): assert np.array_equal(af.mm_int8(a, b, mot), w), (m, k, n, mot)
def teste_estocastico_sem_vies():
    x = np.full(200000, 0.3, np.float32); x[0] = 127; o = np.empty(x.size, np.int8); s = K.L.af_quantize(x.size, K.ptr(x), K.ptr(o), 12345); assert s == 1 and abs(o[1:].mean() - 0.3) < 0.01, o[1:].mean()
    x[:] = -0.3; x[0] = -127; K.L.af_quantize(x.size, K.ptr(x), K.ptr(o), 99); assert abs(o[1:].mean() + 0.3) < 0.01 and o[0] == -127
def teste_nan_aparece():
    a = af.randn(64, 64); a.data[3, 3] = np.nan
    with af.precisao("int8"): assert np.isnan((a @ af.randn(64, 64)).data).any()
def teste_precisao_do_produto():
    a, b = af.randn(128, 128), af.randn(128, 128); w = a.data @ b.data
    for mot in ("rvv",) + (("ime", "ime+rvv") if af.info()["nucleos_com_ime"] else ()):
        with af.precisao("int8", mot): e = np.abs((a @ b).data - w).std() / w.std()
        assert e < 0.03, (mot, e)
def _dados(n=1500):
    g = np.random.default_rng(3); c = g.standard_normal((10, 64)).astype(np.float32); y = g.integers(0, 10, n); return c[y] + 0.9 * g.standard_normal((n, 64)).astype(np.float32), y
def teste_treino_int8_acompanha_float():
    x, y = _dados(); r = {}
    for p in ("float32", "int8"):
        af.manual_seed(1); m = af.keras.Sequential([af.keras.layers.Dense(64, "relu"), af.keras.layers.Dense(10)]); m.compile("adam", "sparse_categorical_crossentropy", ["accuracy"], precision=p)
        m.fit(x[:1000], y[:1000], 50, 5, verbose=0); r[p] = m.evaluate(x[1000:], y[1000:], verbose=0)[1]
    print("   acurácia", r); assert r["float32"] > 0.93 and r["int8"] > r["float32"] - 0.03
def teste_conv_int8():
    F = af.nn.functional
    for g, st, n in [(1, 1, 4), (2, 2, 5), (8, 1, 3), (1, 1, 70)]:
        x, w = af.randn(n, 8, 17, 16, requires_grad=True), af.randn(16, 8 // g, 3, 3, requires_grad=True); y = F.conv2d(x, w, None, st, 1, 1, g); (y * y).sum().backward(); gx, gw = x.grad.data.copy(), w.grad.data.copy(); x.grad = w.grad = None
        with af.precisao("int8"): z = F.conv2d(x, w, None, st, 1, 1, g); (z * z).sum().backward()
        for a, b in ((z.data, y.data), (x.grad.data, gx), (w.grad.data, gw)): e = np.abs(a - b).std() / b.std(); assert e < 0.06, (g, st, n, e)
def teste_inteiro_puro_denso():
    x, y = _dados(); I = af.inteiro; q, e = I.de_float(x); m = I.Sequential(I.Linear(64, 64), I.ReLU(), I.Linear(64, 10)); g = np.random.default_rng(0); perdas = []
    for ep in range(6):
        i = g.permutation(1000)
        for b in range(0, 1000, 50): perdas.append(m.treinar_lote((q[i[b:b + 50]], e), y[i[b:b + 50]], lr=(1, 5)))
    a = m.acuracia((q[1000:], e), y[1000:]); print("   inteiro puro: perda", perdas[0] / 1024, "->", perdas[-1] / 1024, "acurácia", a); assert a > 0.92 and isinstance(perdas[0], int)
    assert all(v.dtype.kind == "i" for v in m.state_dict().values())
def teste_inteiro_puro_sem_float():
    """Nenhuma matriz float aparece durante um passo de treino."""
    I = af.inteiro; m = I.Sequential(I.Conv2d(1, 4, 3, padding=1), I.ReLU(), I.MaxPool2d(2), I.Flatten(), I.Linear(64, 3)); import sys as s; ruins = []
    def espia(fr, ev, arg):
        if ev == "return" and "artflow" in fr.f_code.co_filename:
            ruins.extend((fr.f_code.co_name, k) for k, v in fr.f_locals.items() if (isinstance(v, np.ndarray) and v.dtype.kind == "f") or isinstance(v, float))
    s.setprofile(espia)
    try: m.treinar_lote(np.random.default_rng(0).integers(0, 256, (6, 1, 8, 8), np.uint8), np.array([0, 1, 2, 0, 1, 2]))
    finally: s.setprofile(None)
    assert not ruins, ruins
def teste_inteiro_puro_conv_aprende():
    g = np.random.default_rng(0); y = g.integers(0, 2, 600); x = g.integers(0, 60, (600, 1, 12, 12), np.uint8)
    for i, c in enumerate(y): p = g.integers(1, 10); x[i, 0, p:p + 1, :] += np.uint8(190 * (c == 0)); x[i, 0, :, p:p + 1] += np.uint8(190 * (c == 1))
    I = af.inteiro; m = I.Sequential(I.Conv2d(1, 8, 3, padding=1), I.ReLU(), I.MaxPool2d(2), I.Flatten(), I.Linear(288, 2))
    for ep in range(5):
        for b in range(0, 480, 32): m.treinar_lote(x[b:b + 32], y[b:b + 32], lr=(1, 5))
    a = m.acuracia(x[480:], y[480:]); print("   conv inteira: acurácia", a); assert a > 0.95
if __name__ == "__main__": rodar(globals())

from base import *
import os, tempfile, signal, subprocess, json, math
nn, F, optim = af.nn, af.nn.functional, af.optim
def teste_adam_e_sgd_contra_referencia():
    for nome in ("sgd", "nesterov", "adam", "adamw"):
        p = nn.Parameter(np.linspace(-1, 1, 700, dtype=np.float32)); o = {"sgd": lambda: optim.SGD([p], .1, .9, .01), "nesterov": lambda: optim.SGD([p], .1, .9, .01, True), "adam": lambda: optim.Adam([p], .01, weight_decay=.1), "adamw": lambda: optim.AdamW([p], .01, weight_decay=.1)}[nome]()
        w = p.data.astype(np.float64); m = v = np.zeros(700); g0 = np.random.default_rng(0)
        for t in range(1, 6):
            g = g0.standard_normal(700).astype(np.float32); p.grad = af.Tensor(g); o.step(); g = g.astype(np.float64)
            if "adam" in nome:
                if nome == "adam": g = g + .1 * w
                else: w = w * (1 - .01 * .1)
                m, v = .9 * m + .1 * g, .999 * v + .001 * g * g; w = w - .01 * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
            else: g = g + .01 * w; m = .9 * m + g; w = w - .1 * (g + .9 * m if nome == "nesterov" else m)
        assert np.abs(p.data - w).max() < 2e-5, (nome, np.abs(p.data - w).max())
def teste_keras_completo():
    g = np.random.default_rng(0); K = af.keras; L = K.layers; y = g.integers(0, 3, 300); x = np.zeros((300, 8, 8, 1), np.float32)
    for i, c in enumerate(y): x[i, c * 2:c * 2 + 3, :, 0] = 1
    x += .2 * g.standard_normal(x.shape).astype(np.float32); m = K.Sequential([L.Conv2D(8, 3, padding="same", activation="relu", input_shape=(8, 8, 1)), L.MaxPooling2D(2), L.BatchNormalization(), L.Flatten(), L.Dropout(.1), L.Dense(3, activation="softmax")])
    m.compile(K.optimizers.Adam(5e-3), "sparse_categorical_crossentropy", ["accuracy"]); h = m.fit(x, y, 32, 12, validation_split=.2, verbose=0, callbacks=[K.callbacks.EarlyStopping(patience=4)]); assert max(h.history["val_accuracy"]) > .95, h.history
    p = m.predict(x[:5]); np.testing.assert_allclose(p.sum(1), 1, atol=1e-5); m.summary()
    with tempfile.TemporaryDirectory() as d:
        m.save_weights(d + "/a.safetensors"); n = K.Sequential([L.Conv2D(8, 3, padding="same", activation="relu", input_shape=(8, 8, 1)), L.MaxPooling2D(2), L.BatchNormalization(), L.Flatten(), L.Dropout(.1), L.Dense(3, activation="softmax")]).load_weights(d + "/a.safetensors"); n.eval(); np.testing.assert_array_equal(n.predict(x[:5]), p)
def teste_regressao_e_fita():
    x = np.linspace(-1, 1, 200, dtype=np.float32)[:, None]; m = af.keras.Sequential([af.keras.layers.Dense(32, "tanh"), af.keras.layers.Dense(1)]); m.compile("adam", "mse", ["mae"]); m.optimizer = None; m._cfg["opt"] = af.keras.optimizers.Adam(.01); h = m.fit(x, np.sin(3 * x), 32, 120, verbose=0); assert h.history["loss"][-1] < .006, h.history["loss"][-1]
    w = af.Variable([3.0])
    with af.GradientTape() as fita: l = w * w
    assert fita.gradient(l, w).item() == 6
def teste_arquivo_detecta_estrago():
    with tempfile.TemporaryDirectory() as d:
        a = d + "/x.safetensors"; e = {"a": np.arange(6).reshape(2, 3), "esc": np.float32(3), "b": np.ones(3, np.int8)}; af.save(e, a, {"nota": "oi"}); r, m = af.load(a, True); assert m["nota"] == "oi" and all(np.array_equal(r[k], e[k]) and r[k].shape == np.shape(e[k]) for k in e); b = bytearray(open(a, "rb").read())
        for ruim in (b[:-2], b[:-1] + bytes([b[-1] ^ 1]), b[:5]):
            open(a, "wb").write(ruim)
            try: af.load(a); assert False
            except OSError: pass
_SCRIPT = '''
import sys, os; sys.path.insert(0, sys.argv[1]); import numpy as np, artflow as af, signal
af.manual_seed(5); x = af.randn(320, 16); y = af.randint(0, 4, (320,))
m = af.nn.Sequential(af.nn.Linear(16, 64), af.nn.BatchNorm1d(64), af.nn.ReLU(), af.nn.Dropout(.2), af.nn.Linear(64, 4)); o = af.optim.Adam(m.parameters(), 1e-2)
s = af.TreinoSeguro(sys.argv[2], m, o, a_cada=0); ini = s.passo
for passo, (a, b) in s.lotes(af.data.DataLoader(af.data.TensorDataset(x, y), 32, shuffle=True, semente=1), epocas=3):
    if passo == int(sys.argv[3]): os.kill(os.getpid(), signal.SIGKILL)
    with af.precisao("int8"): l = af.nn.functional.cross_entropy(m(a), b); o.zero_grad(); l.backward()
    o.step(); s.registrar(perda=l.item())
af.save(m, sys.argv[2] + ".fim"); print(ini, len(s.dados["perda"]))
'''
def teste_queda_de_energia():
    raiz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    with tempfile.TemporaryDirectory() as d:
        roda = lambda pasta, q: subprocess.run([sys.executable, "-c", _SCRIPT, raiz, d + "/" + pasta, str(q)], capture_output=True, text=True)
        a = roda("direto", -1); assert a.returncode == 0, a.stderr
        b = roda("queda", 13); assert b.returncode == -signal.SIGKILL, b.stderr
        ult = sorted(os.listdir(d + "/queda"))[-1]; open(f"{d}/queda/{ult}", "r+b").truncate(500)  # e ainda por cima estraga o último arquivo
        c = roda("queda", -1); assert c.returncode == 0, c.stderr; assert "ignorado" in c.stdout and c.stdout.split()[-2:] == ["12", "30"], c.stdout
        x, y = af.load(d + "/direto.fim"), af.load(d + "/queda.fim"); assert all(np.array_equal(x[k], y[k]) for k in x), "continuação diferente do treino direto"
def teste_maquina_do_tempo():
    m = nn.Linear(4, 1); o = optim.SGD(m.parameters(), .1); t = af.MaquinaDoTempo(m, o, a_cada=5); w = m.weight.data.copy(); assert t.ok(1.0); m.weight.data += 100; assert not t.ok(float("nan")); assert np.array_equal(m.weight.data, w) and o.lr == .05 and t.voltas == 1
def teste_crescer_e_podar():
    a, b = nn.Linear(6, 10), nn.Linear(10, 3); m = nn.Sequential(a, nn.GELU(), b); o = optim.Adam(m.parameters(), 1e-2); x = af.randn(20, 6); passo = lambda: (o.zero_grad(), (m(x) ** 2).mean().backward(), o.step()); passo(); y = m(x).data
    af.crescer(a, b, 7, ruido=0); assert a.weight.shape == (17, 6) and b.weight.shape == (3, 17); np.testing.assert_allclose(m(x).data, y, atol=1e-5); passo()
    a.weight.data[4] = 0; a.bias.data[4] = 0; b.weight.data[:, 4] = 0; y = m(x).data; assert af.podar(a, b, 1 / 17 + 1e-6) == 1; np.testing.assert_allclose(m(x).data, y, atol=1e-6); passo(); assert a.weight.shape == (16, 6)
def teste_vai_caber():
    m = nn.Sequential(nn.Linear(100, 200), nn.BatchNorm1d(200), nn.ReLU(), nn.Linear(200, 10)); antes = m[1].running_mean.data.copy(); r = af.vai_caber(m, af.randn(1, 100), 32, verboso=False); assert r["cabe"] and np.array_equal(antes, m[1].running_mean.data); assert not af.vai_caber(m, af.randn(1, 100), 10 ** 8, verboso=False)["cabe"]
def teste_protecao():
    from artflow import placa; v = placa._Vigia(70, 100)
    r = [(v.ajustar(t), v.ritmo)[1] for t in (50, 60, 65, 69, 70, 74, 76)]; assert r == sorted(r, reverse=True) and r[0] == 100 and r[-1] == 5, r
    import time; a = af.randn(400, 400); af.protecao(None, 100); a @ a
    def seg(): t = time.perf_counter(); [a @ a for _ in range(12)]; return time.perf_counter() - t
    livre = min(seg() for _ in range(3)); af.protecao(70, 25); freado = seg(); af.protecao(); print(f"   freio 25%: {freado / livre:.1f}x mais lento"); assert freado > 2.2 * livre
def teste_gpt_decora():
    t = np.array([ord(c) - 97 for c in "abcdefgh" * 40]); m = nn.MiniGPT(8, 32, 1, 2, 16); o = optim.AdamW(m.parameters(), 1e-2); g = np.random.default_rng(0)
    for _ in range(60):
        i = g.integers(0, len(t) - 17, 8); X = np.stack([t[k:k + 17] for k in i]); l = F.cross_entropy(m(af.Tensor(X[:, :-1])).reshape(-1, 8), X[:, 1:].reshape(-1)); o.zero_grad(); l.backward(); o.step()
    assert l.item() < .1, l.item(); assert m.generate([[0, 1, 2]], 8, 0).tolist() == [[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2]]
def teste_fork_e_threads():
    from concurrent.futures import ThreadPoolExecutor; a = af.randn(200, 200); w = (a @ a).data
    with ThreadPoolExecutor(4) as e: assert all(np.array_equal(r.data, w) for r in e.map(lambda _: a @ a, range(12)))
    pid = os.fork()
    if pid == 0: os._exit(0 if np.array_equal((a @ a).data, w) else 1)
    assert os.waitpid(pid, 0)[1] == 0
def teste_erros_claros():
    for f in (lambda: nn.Linear(3, 4)(af.randn(2, 5)), lambda: F.cross_entropy(af.randn(2, 3), np.array([0, 3])), lambda: F.conv2d(af.randn(1, 2, 5, 5), af.randn(1, 3, 3, 3)), lambda: F.mse_loss(af.randn(3, 1), af.randn(3)), lambda: af.inteiro.preparar(np.zeros(3))):
        try: f()
        except (ValueError, TypeError): continue
        raise AssertionError("deveria dar erro")
def teste_agenda_clip_dados():
    p = nn.Parameter(np.zeros(4, np.float32)); o = optim.SGD([p], 1.0); s = optim.CosineAnnealingLR(o, 10, aquecimento=2); v = [o.lr] + [(s.step(), o.lr)[1] for _ in range(10)]; assert v[0] == .5 and v[1] == 1 and v[-1] == 0
    p.grad = af.Tensor(np.full(4, 3, np.float32)); assert abs(optim.clip_grad_norm_([p], 1.0) - 6) < 1e-5 and abs(np.linalg.norm(p.grad.data) - 1) < 1e-4
    d = af.data.DataLoader(af.data.TensorDataset(np.arange(10), np.arange(10)), 4, shuffle=True); assert sorted(np.concatenate([a.data for a, _ in d])) == list(range(10)) and len(d) == 3
if __name__ == "__main__": rodar(globals())

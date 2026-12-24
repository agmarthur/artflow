from base import *
F, nn = af.nn.functional, af.nn
r = af.randn

def longe(*s):  # sem valores perto de 0, onde relu/abs têm quina
    x = r(*s); x.data[np.abs(x.data) < 0.1] = 0.5; return x

def teste_elementares():
    for f in (af.exp, af.tanh, af.sigmoid, F.gelu, F.silu, af.sin, af.cos): checar(f, r(5, 30))
    for f in (af.relu, af.abs, F.leaky_relu): checar(f, longe(5, 30))
    for f in (af.log, af.sqrt, lambda x: x ** 1.5, lambda x: 2 / x): checar(f, af.rand(5, 30) + 0.5)

def teste_binarias_com_broadcast():
    for sa, sb in [((9, 10), (9, 10)), ((9, 10), (10,)), ((9, 10), (9, 1)), ((9, 10), ()), ((1,), (9, 10)), ((4, 1, 5), (3, 1))]:
        for op in (af.add, af.sub, af.mul): checar(op, r(*sa), r(*sb))
        checar(af.div, r(*sa), (af.rand(*sb) + 1).detach())

def teste_reducoes_e_forma():
    checar(lambda x: x.sum(1), r(3, 4, 5)); checar(lambda x: x.mean((0, 2), keepdim=True), r(3, 4, 5)); checar(lambda x: x.var(1), r(3, 6)); checar(lambda x: x.std(), r(3, 6))
    checar(lambda x: x.max(1), af.Tensor(np.random.default_rng(0).permutation(20).reshape(4, 5).astype(np.float32))); checar(lambda x: x.permute(2, 0, 1), r(3, 4, 5)); checar(lambda x: x.T @ x, r(3, 4))
    checar(lambda x: x[1:, ::2], r(4, 6)); checar(lambda x: x[np.array([0, 0, 2])], r(4, 6)); checar(lambda a, b: af.cat([a, b], 1), r(2, 3), r(2, 4)); checar(lambda a, b: af.stack([a, b], 1), r(2, 3), r(2, 3))
    checar(lambda a, b: af.where(a.data > 0, a, b), longe(4, 5), r(4, 5)); checar(lambda x: x.expand(4, 3, 5), r(3, 1)*1 if False else r(3, 5)); checar(lambda x: x.clip(-0.05, 9), longe(4, 5))
    checar(lambda x: af.tril(x), r(5, 5)); checar(lambda x: F.pad2d(x, 2), r(1, 2, 3, 3))

def teste_matmul():
    for a, b in [((3, 4), (4, 5)), ((2, 3, 4), (4, 5)), ((2, 3, 4), (2, 4, 5)), ((2, 2, 3, 4), (2, 2, 4, 5)), ((2, 3, 4), (1, 4, 5)), ((4,), (4, 5)), ((3, 4), (4,)), ((4,), (4,))]: checar(af.matmul, r(*a), r(*b))
    checar(F.linear, r(2, 3, 4), r(5, 4), r(5))

def teste_softmax_norma_perdas():
    checar(F.softmax, r(4, 9)); checar(lambda x: F.softmax(x, 1), r(2, 5, 3)); checar(F.log_softmax, r(4, 9)); y = af.randint(0, 9, (4,))
    checar(lambda x: F.cross_entropy(x, y), r(4, 9)); checar(lambda x: F.cross_entropy(x, y, label_smoothing=0.1), r(4, 9)); checar(lambda x: F.cross_entropy(x, af.tensor([1, -100, 2, 8])), r(4, 9)); checar(lambda x: F.cross_entropy(x, y, reduction="none"), r(4, 9))
    checar(lambda x: F.cross_entropy(x, af.randint(0, 3, (2, 4)) * 0 + 1), r(2, 3, 4)); checar(lambda x: F.binary_cross_entropy_with_logits(x, np.ones((4, 5), np.float32)), r(4, 5)); checar(lambda x: F.huber_loss(x, np.zeros((4, 5), np.float32)), longe(4, 5) * 2 if False else longe(4, 5))
    checar(lambda x, w, b: F.layer_norm(x, w, b), r(4, 16), r(16), r(16)); checar(nn.RMSNorm(16), r(4, 16)); bn = nn.BatchNorm2d(3); checar(lambda x, w, b: bn(x), r(4, 3, 2, 2), bn.weight, bn.bias); bn.eval(); checar(bn, r(4, 3, 2, 2))

def teste_conv():
    for k, s, p, d, g, ci, co in [(3, 1, 0, 1, 1, 2, 3), (3, 1, 1, 1, 1, 2, 3), (3, 2, 1, 1, 1, 2, 4), (2, 2, 0, 1, 1, 1, 2), (3, 1, 2, 2, 1, 2, 2), (3, 1, 1, 1, 2, 4, 6), (3, 2, 1, 1, 4, 4, 4), (5, 3, 4, 1, 1, 1, 1), (1, 1, 0, 1, 1, 3, 2)]:
        checar(lambda x, w, b: F.conv2d(x, w, b, s, p, d, g), r(3, ci, 8, 7), r(co, ci // g, k, k), r(co))
    x = af.Tensor(np.random.default_rng(0).permutation(2 * 2 * 7 * 7).reshape(2, 2, 7, 7).astype(np.float32) / 10)
    checar(lambda x: F.max_pool2d(x, 2), x); checar(lambda x: F.max_pool2d(x, 3, 2, 1), x); checar(lambda x: F.avg_pool2d(x, 2), x); checar(F.adaptive_avg_pool2d, x)

def teste_conv_contra_referencia():
    x, w = r(2, 4, 9, 8), r(6, 2, 3, 3); s, p, d, g = 2, 2, 2, 2
    y = F.conv2d(x, w, None, s, p, d, g).data; X = np.pad(x.data, ((0, 0), (0, 0), (p, p), (p, p))); ref = np.zeros_like(y)
    for n in range(2):
        for o in range(6):
            q = o // 3
            for i in range(y.shape[2]):
                for j in range(y.shape[3]): ref[n, o, i, j] = (X[n, q * 2:q * 2 + 2, i * s:i * s + 5:d, j * s:j * s + 5:d] * w.data[o]).sum()
    np.testing.assert_allclose(y, ref, atol=1e-5)

def teste_camadas_compostas():
    checar(nn.MultiheadAttention(8, 2), r(2, 5, 8), tol=4e-2); m = nn.TransformerBlock(8, 2); checar(lambda x, w: m(x), r(2, 5, 8), m.mlp[0].weight, tol=4e-2)
    for c in (nn.RNN, nn.GRU, nn.LSTM):
        m = c(4, 6, 2); checar(lambda x, w, h: m(x)[0], r(2, 5, 4), m.ih_l0.weight, m.hh_l0.weight, tol=4e-2)
    e = r(7, 4); checar(lambda w: F.embedding(np.array([[1, 1, 3], [0, 6, 1]]), w), e)

def teste_grafo():
    x = af.tensor([2.0], requires_grad=True); y = x * x; z = y * y + y; z.backward(); assert x.grad.item() == 4 * 8 + 4
    z = (x * 3); z.backward(retain_graph=True); z.backward(); assert x.grad.item() == 42
    try: z.backward(); assert False
    except RuntimeError: pass
    a = af.tensor([1.0], requires_grad=True); b = af.tensor([1.0], requires_grad=True); (a + b).backward(); a.grad.data *= 5; assert b.grad.item() == 1  # não divide memória
    y = x
    for _ in range(5000): y = y + 0.001
    y.backward()
    with af.no_grad(): assert not (x * 2).requires_grad
    assert af.grad(x * x, x).item() == 4
def teste_troca_de_eixos_grande():
    x = r(12, 9, 11, 13)
    for d in [(0, 2, 3, 1), (3, 1, 0, 2), (1, 0, 3, 2)]: np.testing.assert_array_equal(x.permute(*d).exp().data, af.exp(af.Tensor(np.ascontiguousarray(x.data.transpose(d)))).data)
    y = af.Tensor(x.data[::-1, :, ::2]); np.testing.assert_array_equal((y * 2).data, x.data[::-1, :, ::2] * 2); np.testing.assert_array_equal(af.functional.softmax(y).data, af.functional.softmax(af.Tensor(y.data.copy())).data)
    a = r(12, 9, 11, 13, requires_grad=True); (a.permute(0, 2, 3, 1) * x.permute(0, 2, 3, 1)).sum().backward(); np.testing.assert_array_equal(a.grad.data, x.data)
if __name__ == "__main__": rodar(globals())

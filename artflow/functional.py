"""Funções de rede neural (equivale a torch.nn.functional)."""
import numpy as np
from . import nucleo as K, autograd as T
from .nucleo import L, Geo, ptr, f32, estado
from .autograd import Tensor, _op, _arr, relu, gelu, silu, sigmoid, tanh, leaky_relu  # noqa: F401


def linear(x, w, b=None):
    """y = x·wᵀ + b, com w no formato (saída, entrada) igual ao PyTorch."""
    mot = estado.motor
    X = f32(x.data).reshape(-1, x.shape[-1])
    y = K.mm(X, w.data, tb=True, motor=mot)
    if b is not None:
        y = K.binario(0, y, b.data)

    def volta(g):
        G = f32(g).reshape(-1, g.shape[-1])
        s = K.semente_estocastica() if mot >= 0 else 0
        r = (K.mm(G, w.data, motor=mot, sa=s).reshape(x.shape) if x.requires_grad else None,
             K.mm(G, X, ta=True, motor=mot, sa=s) if w.requires_grad else None)
        return r if b is None else r + (G.sum(0),)
    return _op(y.reshape(x.shape[:-1] + (w.shape[0],)), (x, w) if b is None else (x, w, b), volta)


def _saida(n, k, s, p, d=1):
    o = (n + 2 * p - d * (k - 1) - 1) // s + 1
    if o < 1:
        raise ValueError(f"imagem de lado {n} é pequena demais para filtro {k} (passo {s}, borda {p})")
    return o


def conv2d(x, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    """x: (N, C, H, W); w: (saída, C/groups, kh, kw)."""
    n, c, h, wd = x.shape
    oc, ci, kh, kw = w.shape
    if c != ci * groups or oc % groups:
        raise ValueError(f"conv2d: a entrada tem {c} canais, mas o filtro espera {ci * groups}")
    if padding == "same":
        if stride != 1 or kh != kw or kh % 2 == 0:
            raise ValueError("padding='same' precisa de stride=1 e filtro quadrado de lado ímpar")
        padding = dilation * (kh - 1) // 2
    g = Geo(n, c, h, wd, oc, _saida(h, kh, stride, padding, dilation), _saida(wd, kw, stride, padding, dilation), kh, kw, stride, padding, dilation, groups)
    X, W, mot = f32(x.data), f32(w.data), estado.motor
    y = np.empty((n, oc, g.oh, g.ow), np.float32)
    L.af_conv(K.ctypes.addressof(g), ptr(X), ptr(W), ptr(y), mot)
    if b is not None:
        y += b.data.reshape(1, -1, 1, 1)

    def volta(gy):
        gy = f32(gy)
        gx = np.zeros_like(X) if x.requires_grad else None
        gw = np.zeros_like(W) if w.requires_grad else None
        L.af_conv_back(K.ctypes.addressof(g), ptr(X), ptr(W), ptr(gy), None if gx is None else ptr(gx), None if gw is None else ptr(gw), mot,
                       K.semente_estocastica() if mot >= 0 else 0)
        return (gx, gw) if b is None else (gx, gw, gy.sum((0, 2, 3)))
    return _op(y, (x, w) if b is None else (x, w, b), volta)


def max_pool2d(x, k, stride=None, padding=0):
    s = stride or k
    n, c, h, w = x.shape
    if padding * 2 > k:
        raise ValueError("max_pool2d: a borda pode ter no máximo metade do filtro")
    g = Geo(n, c, h, w, c, _saida(h, k, s, padding), _saida(w, k, s, padding), k, k, s, padding, 1, 1)
    X = f32(x.data)
    y = np.empty((n, c, g.oh, g.ow), np.float32)
    idx = np.empty(y.shape, np.int32)
    L.af_maxpool(n * c, K.ctypes.addressof(g), ptr(X), ptr(y), ptr(idx))

    def volta(gy):
        gx = np.zeros_like(X)
        gy = f32(gy)
        L.af_maxpool_back(n * c, h * w, g.oh * g.ow, ptr(idx), ptr(gy), ptr(gx))
        return (gx,)
    return _op(y, (x,), volta)


def avg_pool2d(x, k, stride=None):
    if stride not in (None, k):
        raise NotImplementedError("avg_pool2d só aceita stride igual ao tamanho do filtro")
    n, c, h, w = x.shape
    a, b = h // k, w // k
    return x[:, :, :a * k, :b * k].reshape(n, c, a, k, b, k).mean((3, 5))


def adaptive_avg_pool2d(x, saida=1):
    if saida != 1:
        raise NotImplementedError("só saída 1×1 (média global)")
    return x.mean((2, 3), keepdim=True)


def softmax(x, dim=-1):
    if dim % x.ndim != x.ndim - 1:
        return softmax(x.transpose(dim, -1)).transpose(dim, -1)
    X, d = f32(x.data), x.shape[-1]
    y = np.empty_like(X)
    L.af_softmax(X.size // d, d, ptr(X), ptr(y), 0)

    def volta(g):
        g, o = f32(g), np.empty_like(X)
        L.af_softmax_back(X.size // d, d, ptr(y), ptr(g), ptr(o))
        return (o,)
    return _op(y, (x,), volta)


def _logp(X):
    y, d = np.empty_like(X), X.shape[-1]
    L.af_softmax(X.size // d, d, ptr(X), ptr(y), 1)
    return y


def log_softmax(x, dim=-1):
    if dim % x.ndim != x.ndim - 1:
        return log_softmax(x.transpose(dim, -1)).transpose(dim, -1)
    y = _logp(f32(x.data))
    return _op(y, (x,), lambda g: (g - K.unario(0, y) * g.sum(-1, keepdims=True),))


def cross_entropy(x, alvo, ignore_index=-100, label_smoothing=0.0, reduction="mean"):
    """x: (N, C) ou (N, C, ...). alvo: classes inteiras (N, ...) ou probabilidades com a forma de x."""
    if x.ndim > 2:
        x = x.permute(0, *range(2, x.ndim), 1)
        a = _arr(alvo)
        if a.dtype.kind == "f":
            alvo = np.moveaxis(a, 1, -1)
        elif a.shape != x.shape[:-1]:
            raise ValueError(f"cross_entropy: classes no eixo 1; alvo deveria ser {x.shape[:-1]}, veio {a.shape}. Com as classes no fim, use x.reshape(-1, C) e alvo.reshape(-1)")
    X = f32(x.data).reshape(-1, x.shape[-1])
    a, c = _arr(alvo), X.shape[-1]
    lp = _logp(X)
    if a.dtype.kind == "f":
        alvo_p, val = a.reshape(X.shape).astype(np.float32), np.ones(len(X), bool)
    else:
        a = a.reshape(-1).astype(np.int64)
        if len(a) != len(X):
            raise ValueError(f"cross_entropy: {len(X)} previsões para {len(a)} alvos")
        val = a != ignore_index
        if val.any() and (a[val].min() < 0 or a[val].max() >= c):
            raise ValueError(f"cross_entropy: alvo fora de 0..{c - 1}")
        alvo_p = np.zeros_like(X)
        alvo_p[np.nonzero(val)[0], a[val]] = 1
    if label_smoothing:
        alvo_p[val] = alvo_p[val] * (1 - label_smoothing) + label_smoothing / c
    por = -(np.where(alvo_p != 0, alvo_p * lp, 0)).sum(-1)
    n = {"mean": max(int(val.sum()), 1), "sum": 1, "none": 1}[reduction]
    r = por.reshape(x.shape[:-1]) if reduction == "none" else np.asarray(por.sum() / n, np.float32)

    def volta(g):
        p = K.unario(0, lp)
        d = p * alvo_p.sum(-1, keepdims=True) - alvo_p
        d[~val] = 0
        k = g.reshape(-1, 1) if reduction == "none" else g / n
        return ((d * k).astype(np.float32).reshape(x.shape),)
    return _op(r, (x,), volta)


def nll_loss(lp, alvo): return -lp[np.arange(len(lp)), _arr(alvo)].mean()


def _red(t, r): return t.mean() if r == "mean" else t.sum() if r == "sum" else t


def _mesma(x, y):
    y = y if isinstance(y, Tensor) else Tensor(y)
    if x.shape != y.shape:
        raise ValueError(f"a perda precisa de formas iguais: previsão {x.shape}, alvo {y.shape}")
    return y


def mse_loss(x, y, reduction="mean"): d = x - _mesma(x, y); return _red(d * d, reduction)
def l1_loss(x, y, reduction="mean"): return _red((x - _mesma(x, y)).abs(), reduction)


def huber_loss(x, y, delta=1.0, reduction="mean"):
    d = x - _mesma(x, y)
    a = d.abs()
    return _red(T.where(a.data <= delta, d * d * 0.5, (a - 0.5 * delta) * delta), reduction)


def binary_cross_entropy_with_logits(x, y, reduction="mean"):
    y = _mesma(x, y)
    X, Y = x.data, y.data.astype(np.float32)
    v = np.maximum(X, 0) - X * Y + np.log1p(np.exp(-np.abs(X)))
    return _red(_op(v, (x,), lambda g: (g * (K.unario(3, X) - Y),)), reduction)


def binary_cross_entropy(p, y, reduction="mean"):
    y = _mesma(p, y)
    p = p.clip(1e-7, 1 - 1e-7)
    return _red(-(y * p.log() + (1 - y) * (1 - p).log()), reduction)


def dropout(x, p=0.5, training=True):
    if not training or p <= 0:
        return x
    if p >= 1:
        return x * 0.0
    m = (T.gerador().random(x.shape, np.float32) >= p).astype(np.float32) / np.float32(1 - p)
    return _op(K.binario(2, x.data, m), (x,), lambda g: (K.binario(2, g, m),))


def _normalizar(x, d, eps):
    X = f32(x.data)
    y, inv = np.empty_like(X), np.empty(X.size // d, np.float32)
    L.af_norm(X.size // d, d, ptr(X), ptr(y), ptr(inv), eps)

    def volta(g):
        g, o = f32(g), np.empty_like(X)
        L.af_norm_back(X.size // d, d, ptr(y), ptr(inv), ptr(g), ptr(o))
        return (o,)
    return _op(y, (x,), volta)


def layer_norm(x, peso=None, vies=None, eps=1e-5):
    d = peso.data.size if peso is not None else x.shape[-1]
    y = _normalizar(x, d, eps)
    if peso is not None:
        y = y * peso
    return y if vies is None else y + vies


def embedding(i, w):
    i = _arr(i).astype(np.int64)
    if i.size and (i.min() < 0 or i.max() >= w.shape[0]):
        raise IndexError(f"embedding: índice fora de 0..{w.shape[0] - 1}")

    def volta(g):
        z, g = np.zeros_like(w.data), f32(g)
        q = np.ascontiguousarray(i.reshape(-1))
        L.af_scatter_add(q.size, w.shape[1], ptr(q), ptr(g), ptr(z))
        return (z,)
    return _op(np.take(w.data, i, axis=0), (w,), volta)


def one_hot(i, n):
    return Tensor(np.eye(n, dtype=np.float32)[_arr(i).astype(np.int64)])


def pad2d(x, p):
    return _op(np.pad(x.data, ((0, 0), (0, 0), (p, p), (p, p))), (x,), lambda g: (g[:, :, p:g.shape[2] - p, p:g.shape[3] - p],))


def scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False, dropout_p=0.0, training=True):
    """attn_mask booleana (True = pode olhar) ou float (somada)."""
    s = (q @ k.transpose(-1, -2)) * (1.0 / np.sqrt(q.shape[-1]))
    if is_causal:
        m = np.tril(np.ones(s.shape[-2:], bool))
        s = T.where(m, s, -1e30)
    if attn_mask is not None:
        m = _arr(attn_mask)
        s = T.where(m, s, -1e30) if m.dtype == bool else s + Tensor(m)
    return dropout(softmax(s), dropout_p, training) @ v

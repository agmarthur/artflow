"""Treino 100% com números inteiros: ida, volta e atualização dos pesos sem nenhum float.

Cada tensor é um int8 com um expoente: valor = m · 2^e. Os produtos usam a IME (ou RVV); o peso
mestre é int32 com 20 bits de fração e só a versão int8 dele entra nas contas.

    rede = af.inteiro.Sequential(af.inteiro.Linear(784, 128), af.inteiro.ReLU(), af.inteiro.Linear(128, 10))
    for x, y in lotes:
        perda = rede.treinar_lote(x_uint8, y, lr=(1, 4))      # lr = 1/2^4
"""
import numpy as np
from . import nucleo as K, autograd as T
from .nucleo import L, Geo, ptr

FRAC = 20                 # bits de fração do peso mestre
_LIM = 1 << 27            # pesos ficam em ±128


def _raiz(n):
    """Raiz quadrada inteira."""
    import math
    return math.isqrt(n)


def requant(a, estocastico=False):
    """int32 -> (int8, deslocamento)."""
    a = np.ascontiguousarray(a, np.int32)
    o = np.empty(a.shape, np.int8)
    return o, L.af_int_requant(a.size, ptr(a), ptr(o), K.semente_estocastica() if estocastico else 0)


def preparar(x):
    """Entrada int -> (int8, expoente). uint8 (imagens) vira 0..127 com o valor em 0..1."""
    x = np.asarray(x)
    if x.dtype == np.uint8:
        return (x >> 1).astype(np.int8), -7
    if x.dtype == np.int8:
        return np.maximum(x, -127), -7
    if x.dtype.kind == "i":
        m, s = requant(x)
        return m, s
    raise TypeError("o treino inteiro recebe uint8, int8 ou int32; para float use af.inteiro.de_float(x)")


def de_float(x):
    """Converte dados float para inteiros uma única vez, antes do treino."""
    x = np.asarray(x, np.float32)
    e = int(np.ceil(np.log2(max(float(np.abs(x).max()), 1e-30)))) - 7
    return np.clip(np.rint(x / 2.0 ** e), -127, 127).astype(np.int8), e


class _Peso:
    def __init__(self, forma, entradas):
        lim = (1 << FRAC) // max(_raiz(entradas), 1)
        self.w = T.gerador().integers(-lim, lim + 1, forma, np.int32) if entradas else np.zeros(forma, np.int32)
        self.v = np.zeros(forma, np.int32)

    def int8(self):
        m, s = requant(self.w)
        return m, s - FRAC

    def atualizar(self, g, eg, lr, mom, lote):
        """w −= lr · g · 2^eg / lote, com momento 1 − 1/2^mom."""
        num, exp = lr
        # escala: g·2^eg em unidades de 2^-FRAC; a divisão pelo lote entra no multiplicador em Q12
        mul = max(1, (num << 12) // lote)
        L.af_int_update(g.size, ptr(self.w), ptr(self.v), ptr(g), mul, exp + 12 - eg - FRAC, mom, _LIM)


def _desloca(a, s):
    """a · 2^s com arredondamento, em inteiros."""
    if s >= 0:
        return a << min(s, 30)
    s = min(-s, 31)
    return (a.astype(np.int64) + (1 << (s - 1)) >> s).astype(np.int32)


class Camada:
    def pesos(self): return []
    def ida(self, x, e, treino): raise NotImplementedError
    def volta(self, g, e, primeira): raise NotImplementedError


class Linear(Camada):
    def __init__(self, entrada, saida):
        self.peso, self.vies = _Peso((entrada, saida), entrada), _Peso((saida,), 0)

    def pesos(self): return [self.peso, self.vies]

    def ida(self, x, e, treino):
        w, ew = self.peso.int8()
        y = K.mm_int8(x, w)
        y += _desloca(self.vies.w, -FRAC - (e + ew))
        if treino:
            self._m = (x, e, w, ew)
        y, s = requant(y)
        return y, e + ew + s

    def volta(self, g, e, primeira):
        x, ex, w, ew = self._m
        self.gw, self.egw = K.mm_int8(x, g, ta=True), ex + e
        self.gb, self.egb = g.sum(0, dtype=np.int32), e
        if primeira:
            return None, 0
        gx, s = requant(K.mm_int8(g, w, tb=True), True)
        return gx, e + ew + s

    def atualizar(self, lr, mom, lote):
        self.peso.atualizar(self.gw, self.egw, lr, mom, lote)
        self.vies.atualizar(self.gb, self.egb, lr, mom, lote)


class Conv2d(Camada):
    def __init__(self, entrada, saida, filtro, stride=1, padding=0):
        self.c, self.o, self.k, self.s, self.p = entrada, saida, filtro, stride, padding
        n = entrada * filtro * filtro
        self.peso, self.vies = _Peso((saida, n), n), _Peso((saida,), 0)

    def pesos(self): return [self.peso, self.vies]

    def ida(self, x, e, treino):
        n, c, h, w_ = x.shape
        oh, ow = (h + 2 * self.p - self.k) // self.s + 1, (w_ + 2 * self.p - self.k) // self.s + 1
        g = Geo(n, c, h, w_, self.o, oh, ow, self.k, self.k, self.s, self.p, 1, 1)
        x = np.ascontiguousarray(x)
        col = np.empty((c * self.k * self.k, n * oh * ow), np.int8)
        L.af_im2col_i8(K.ctypes.addressof(g), ptr(x), ptr(col))
        w, ew = self.peso.int8()
        y = K.mm_int8(w, col)
        y += _desloca(self.vies.w, -FRAC - (e + ew))[:, None]
        if treino:
            self._m = (g, x.shape, col, e, w, ew)
        y, s = requant(y)
        return np.ascontiguousarray(y.reshape(self.o, n, oh, ow).transpose(1, 0, 2, 3)), e + ew + s

    def volta(self, g, e, primeira):
        geo, forma, col, ex, w, ew = self._m
        G = np.ascontiguousarray(g.transpose(1, 0, 2, 3)).reshape(self.o, -1)
        self.gw, self.egw = K.mm_int8(G, col, tb=True), ex + e
        self.gb, self.egb = G.sum(1, dtype=np.int32), e
        if primeira:
            return None, 0
        gc, gx = K.mm_int8(w, G, ta=True), np.zeros(forma, np.int32)
        L.af_col2im_i32(K.ctypes.addressof(geo), ptr(gc), ptr(gx))
        gx, s = requant(gx, True)
        return gx, e + ew + s

    atualizar = Linear.atualizar


class ReLU(Camada):
    def ida(self, x, e, treino):
        if treino:
            self._m = x > 0
        return np.maximum(x, 0), e

    def volta(self, g, e, primeira): return g * self._m, e


class MaxPool2d(Camada):
    def __init__(self, k): self.k = k

    def ida(self, x, e, treino):
        n, c, h, w = x.shape
        k, a, b = self.k, h // self.k, w // self.k
        t = x[:, :, :a * k, :b * k].reshape(n, c, a, k, b, k).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, a, b, k * k)
        i = t.argmax(-1)[..., None]
        if treino:
            self._m = (x.shape, i)
        return np.take_along_axis(t, i, -1)[..., 0], e

    def volta(self, g, e, primeira):
        (n, c, h, w), i = self._m
        k, a, b = self.k, h // self.k, w // self.k
        t = np.zeros((n, c, a, b, k * k), np.int8)
        np.put_along_axis(t, i, g[..., None], -1)
        z = np.zeros((n, c, h, w), np.int8)
        z[:, :, :a * k, :b * k] = t.reshape(n, c, a, b, k, k).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, a * k, b * k)
        return z, e


class Flatten(Camada):
    def ida(self, x, e, treino): self._m = x.shape; return x.reshape(len(x), -1), e
    def volta(self, g, e, primeira): return g.reshape(self._m), e


class Sequential:
    def __init__(self, *camadas): self.camadas = list(camadas)

    def ida(self, x, treino=False):
        x, e = x if isinstance(x, tuple) else preparar(x)
        for c in self.camadas:
            x, e = c.ida(x, e, treino)
        return x, e

    __call__ = ida

    def treinar_lote(self, x, y, lr=(1, 4), momento=3):
        """Um passo completo. lr = (a, b) significa a/2^b; momento = 1 − 1/2^momento (0 desliga).

        Devolve a perda média × 1024 (inteiro).
        """
        o, e = self.ida(x, True)
        y = np.ascontiguousarray(y, np.int32)
        n, d = o.shape
        if len(y) != n or y.min() < 0 or y.max() >= d:
            raise ValueError(f"alvos precisam ser {n} classes entre 0 e {d - 1}")
        g32 = np.empty((n, d), np.int32)
        o = np.ascontiguousarray(o)
        perda = L.af_int_softmax_ce(n, d, ptr(o), e, ptr(y), ptr(g32))
        g, s = requant(g32, True)
        e = s - 15
        for i in range(len(self.camadas) - 1, -1, -1):
            g, e = self.camadas[i].volta(g, e, i == 0)
            if g is None:
                break
        for c in self.camadas:
            if c.pesos():
                c.atualizar(lr, momento, n)
        return perda // n

    def prever(self, x, lote=256):
        """Classe de cada exemplo."""
        x, e = x if isinstance(x, tuple) else preparar(x)
        return np.concatenate([self.ida((x[i:i + lote], e))[0].argmax(-1) for i in range(0, len(x), lote)])

    def acuracia(self, x, y): return float((self.prever(x) == np.asarray(y)).mean())

    def state_dict(self):
        return {f"{i}.{'peso' if j == 0 else 'vies'}": p.w for i, c in enumerate(self.camadas) for j, p in enumerate(c.pesos())}

    def load_state_dict(self, d):
        for k, v in self.state_dict().items():
            if d[k].shape != v.shape:
                raise ValueError(f"{k}: forma {d[k].shape}, esperado {v.shape}")
            v[...] = d[k]

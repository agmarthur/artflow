"""Tensor com derivação automática (estilo PyTorch)."""
from contextlib import contextmanager
import numpy as np
from . import nucleo as K
from .nucleo import L, ptr, f32, estado

_gerador = np.random.default_rng()


def manual_seed(n):
    """Fixa todos os sorteios da biblioteca."""
    global _gerador
    _gerador = np.random.default_rng(n)
    K.fixar_semente(1 + n * 1000003)


def gerador():
    return _gerador


@contextmanager
def no_grad():
    antes, estado.grad = estado.grad, False
    try:
        yield
    finally:
        estado.grad = antes


@contextmanager
def enable_grad():
    antes, estado.grad = estado.grad, True
    try:
        yield
    finally:
        estado.grad = antes


def _encolher(g, forma):
    """Desfaz o broadcast somando os eixos repetidos."""
    if g.shape == forma:
        return g
    extra = g.ndim - len(forma)
    if extra > 0:
        g = g.sum(axis=tuple(range(extra)))
    eixos = tuple(i for i, n in enumerate(forma) if n == 1 and g.shape[i] != 1)
    if eixos:
        g = g.sum(axis=eixos, keepdims=True)
    return g.reshape(forma)


def _arr(x, dtype=None):
    if isinstance(x, Tensor):
        x = x.data
    a = np.asarray(x, dtype=dtype)
    if dtype is None and a.dtype == np.float64:
        a = a.astype(np.float32)
    return a


def _cont(a):
    return a if a.flags.c_contiguous or a.dtype != np.float32 else f32(a)


class Tensor:
    __array_priority__ = 1000

    def __init__(self, data, requires_grad=False, dtype=None):
        self.data = _arr(data, dtype)
        if requires_grad and self.data.dtype.kind != "f":
            raise TypeError("só tensores float podem ter requires_grad=True")
        self.requires_grad = requires_grad
        self.grad = None
        self._pais = ()
        self._volta = None

    # ---- básico
    shape = property(lambda s: s.data.shape)
    ndim = property(lambda s: s.data.ndim)
    dtype = property(lambda s: s.data.dtype)
    T = property(lambda s: s.transpose(-1, -2) if s.ndim == 2 else s.permute(*range(s.ndim)[::-1]))
    is_leaf = property(lambda s: s._volta is None)

    def size(self, d=None): return self.shape if d is None else self.shape[d]
    def dim(self): return self.ndim
    def numel(self): return self.data.size
    def __len__(self): return self.shape[0]
    def item(self): return self.data.item()
    def tolist(self): return self.data.tolist()
    def numpy(self): return self.data
    def __array__(self, dtype=None, copy=None): return self.data if dtype is None else self.data.astype(dtype)
    def detach(self): return Tensor(self.data)
    def clone(self): return _op(self.data.copy(), (self,), lambda g: (g,))
    def float(self): return self.to(np.float32)
    def long(self): return Tensor(self.data.astype(np.int64))
    def int(self): return Tensor(self.data.astype(np.int32))
    def to(self, dtype): return _op(self.data.astype(dtype), (self,), lambda g: (g.astype(self.dtype),))
    def requires_grad_(self, v=True): self.requires_grad = v; return self
    def __bool__(self): return bool(self.data)
    def __float__(self): return float(self.data)
    def __int__(self): return int(self.data)
    def __iter__(self): return (self[i] for i in range(len(self)))
    __hash__ = object.__hash__

    def __repr__(self):
        s = np.array2string(self.data, precision=4, separator=", ", threshold=200, prefix="tensor(")
        return f"tensor({s}" + (", requires_grad=True" if self.requires_grad else "") + (f", dtype={self.dtype}" if self.dtype != np.float32 else "") + ")"

    # ---- derivação
    def backward(self, grad=None, retain_graph=False):
        """Calcula os gradientes e soma em .grad de cada folha."""
        if not self.requires_grad:
            raise RuntimeError("este tensor não depende de nada com requires_grad=True")
        for t, g in _percorrer(self, grad, retain_graph).values():
            if t.is_leaf or getattr(t, "_guardar", False):
                if t.grad is None:
                    t.grad = Tensor(np.array(g, dtype=t.dtype, order="C"))
                else:
                    K.somar_em(t.grad.data, g)

    def retain_grad(self): self._guardar = True; return self
    def zero_grad(self): self.grad = None

    # ---- contas
    def __add__(self, o): return add(self, o)
    def __sub__(self, o): return sub(self, o)
    def __mul__(self, o): return mul(self, o)
    def __truediv__(self, o): return div(self, o)
    def __radd__(self, o): return add(o, self)
    def __rsub__(self, o): return sub(o, self)
    def __rmul__(self, o): return mul(o, self)
    def __rtruediv__(self, o): return div(o, self)
    def __neg__(self): return mul(self, -1.0)
    def __matmul__(self, o): return matmul(self, o)
    def __rmatmul__(self, o): return matmul(o, self)
    def __pow__(self, p): return pow(self, p)

    def _no_lugar(self, o, f):
        if estado.grad and self.requires_grad:
            raise RuntimeError("operação no lugar (+=, -=...) em tensor com gradiente: use dentro de no_grad()")
        self.data[...] = f(self.data, _arr(o))
        return self

    def __iadd__(self, o): return self._no_lugar(o, np.add)
    def __isub__(self, o): return self._no_lugar(o, np.subtract)
    def __imul__(self, o): return self._no_lugar(o, np.multiply)
    def __itruediv__(self, o): return self._no_lugar(o, np.divide)
    def zero_(self): self.data[...] = 0; return self
    def copy_(self, o): self.data[...] = _arr(o); return self

    def __eq__(self, o): return Tensor(self.data == _arr(o))
    def __ne__(self, o): return Tensor(self.data != _arr(o))
    def __lt__(self, o): return Tensor(self.data < _arr(o))
    def __le__(self, o): return Tensor(self.data <= _arr(o))
    def __gt__(self, o): return Tensor(self.data > _arr(o))
    def __ge__(self, o): return Tensor(self.data >= _arr(o))
    def __invert__(self): return Tensor(~self.data)

    def argmax(self, dim=None): return Tensor(np.asarray(self.data.argmax(axis=dim)))
    def argmin(self, dim=None): return Tensor(np.asarray(self.data.argmin(axis=dim)))
    def any(self): return bool(self.data.any())
    def all(self): return bool(self.data.all())

    def __getitem__(self, i):
        i = tuple(_arr(k) if isinstance(k, (Tensor, list)) else k for k in i) if isinstance(i, tuple) else (_arr(i) if isinstance(i, (Tensor, list)) else i)
        simples = all(isinstance(k, (int, slice, type(None), type(Ellipsis), np.integer)) for k in (i if isinstance(i, tuple) else (i,)))

        def volta(g):
            z = np.zeros_like(self.data)
            if simples:
                z[i] += g
            else:
                np.add.at(z, i, g)
            return (z,)
        return _op(np.array(self.data[i]), (self,), volta)

    def __setitem__(self, i, v):
        if estado.grad and self.requires_grad:
            raise RuntimeError("não dá para alterar um tensor com gradiente: use dentro de no_grad()")
        self.data[_arr(i) if isinstance(i, Tensor) else i] = _arr(v)

    # ---- forma
    def reshape(self, *s):
        s = s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s
        return _op(self._cont().reshape(s), (self,), lambda g: (_cont(g).reshape(self.shape),))
    view = reshape
    def _cont(self): return _cont(self.data)

    def flatten(self, start_dim=0):
        return self.reshape(self.shape[:start_dim] + (-1,))

    def permute(self, *d):
        d = tuple(d[0]) if len(d) == 1 and isinstance(d[0], (tuple, list)) else d
        inv = tuple(np.argsort([k % self.ndim for k in d]))
        # só muda a forma de olhar a memória; a cópia acontece quando (e se) uma conta precisar
        return _op(self.data.transpose(d), (self,), lambda g: (g.transpose(inv),))

    def transpose(self, a, b):
        d = list(range(self.ndim))
        d[a], d[b] = d[b], d[a]
        return self.permute(*d)

    def unsqueeze(self, d): return self.reshape(np.expand_dims(self.data, d).shape)
    def squeeze(self, d=None): return self.reshape((self.data.squeeze() if d is None else self.data.squeeze(d) if self.shape[d] == 1 else self.data).shape)
    def expand(self, *s):
        s = s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s
        s = tuple(self.shape[i - len(s) + self.ndim] if n == -1 else n for i, n in enumerate(s))
        return _op(np.array(np.broadcast_to(self.data, s)), (self,), lambda g: (_encolher(g, self.shape),))

    # ---- reduções
    def sum(self, dim=None, keepdim=False):
        d = self.data
        if dim is None and d.dtype == np.float32 and d.flags.c_contiguous and not keepdim:
            r = np.float32(L.af_sum(d.size, ptr(d), 0))
        else:
            r = d.sum(axis=dim, keepdims=keepdim)

        def volta(g):
            if dim is not None and not keepdim:
                g = np.expand_dims(g, dim)
            return (np.array(np.broadcast_to(g, self.shape), dtype=self.dtype),)
        return _op(np.asarray(r), (self,), volta)

    def mean(self, dim=None, keepdim=False):
        s = self.sum(dim, keepdim)
        return s * (max(s.data.size, 1) / max(self.data.size, 1))

    def var(self, dim=None, keepdim=False, unbiased=True):
        d = self - self.mean(dim, True if dim is not None else False)
        s = (d * d).sum(dim, keepdim)
        n = self.data.size / max(s.data.size, 1)
        return s * (1.0 / max(n - (1 if unbiased else 0), 1e-12))

    def std(self, dim=None, keepdim=False, unbiased=True): return sqrt(self.var(dim, keepdim, unbiased))

    def _ext(self, f, dim, keepdim):
        r = f(self.data, axis=dim, keepdims=True)

        def volta(g):
            if not keepdim and dim is not None:
                g = np.expand_dims(g, dim)
            m = (self.data == r)
            return ((g * m / m.sum(axis=dim, keepdims=True)).astype(self.dtype),)
        return _op(r if keepdim else np.asarray(r.reshape(()) if dim is None else r.squeeze(dim)), (self,), volta)

    def max(self, dim=None, keepdim=False): return self._ext(np.max, dim, keepdim)
    def min(self, dim=None, keepdim=False): return self._ext(np.min, dim, keepdim)
    def norm(self): return sqrt((self * self).sum())
    def clip(self, lo=None, hi=None):
        return _op(np.clip(self.data, lo, hi), (self,), lambda g: (g * ((self.data >= (-np.inf if lo is None else lo)) & (self.data <= (np.inf if hi is None else hi))),))
    clamp = clip


def _op(dado, pais, volta):
    """Cria o resultado de uma operação e guarda como voltar por ela."""
    t = Tensor.__new__(Tensor)
    t.data = dado if isinstance(dado, np.ndarray) else np.asarray(dado)
    t.grad, t._pais, t._volta = None, (), None
    t.requires_grad = estado.grad and any(p.requires_grad for p in pais)
    if t.requires_grad:
        t._pais, t._volta = pais, volta
    return t


def _percorrer(raiz, grad, manter, alvos=None):
    if grad is None:
        if raiz.data.size != 1:
            raise RuntimeError("backward() sem argumento só funciona em um único número (ex.: a perda)")
        grad = np.ones_like(raiz.data)
    grad = np.broadcast_to(_arr(grad), raiz.shape).astype(raiz.dtype)
    ordem, vistos, pilha = [], set(), [(raiz, False)]
    while pilha:
        t, pronto = pilha.pop()
        if pronto:
            ordem.append(t)
        elif id(t) not in vistos:
            vistos.add(id(t))
            pilha.append((t, True))
            pilha.extend((p, False) for p in t._pais if p.requires_grad and id(p) not in vistos)
    grads, meus, saida = {id(raiz): grad}, set(), {}
    for t in reversed(ordem):
        g = grads.pop(id(t), None)
        if g is None:
            continue
        if t.is_leaf or getattr(t, "_guardar", False) or (alvos and id(t) in alvos):
            saida[id(t)] = (t, g)
        if t._volta is None:
            continue
        if t._volta is _ja_usado:
            _ja_usado()
        for p, gp in zip(t._pais, t._volta(g)):
            if gp is None or not p.requires_grad:
                continue
            k = id(p)
            if k not in grads:
                grads[k] = gp
            elif k in meus:
                K.somar_em(grads[k], gp)
            else:
                grads[k] = K.binario(0, grads[k], gp)
                meus.add(k)
        if not manter:
            # solta a memória das ativações assim que não são mais necessárias
            t._volta, t._pais = _ja_usado, ()
    return saida


def _ja_usado(*_):
    raise RuntimeError("este grafo já foi usado: chame backward(retain_graph=True) na primeira vez")


def grad(saida, entradas, grad_outputs=None, retain_graph=False):
    """Gradientes de `saida` em relação a `entradas`, sem mexer em .grad."""
    um = isinstance(entradas, Tensor)
    ents = [entradas] if um else list(entradas)
    r = _percorrer(saida, grad_outputs, retain_graph, {id(e) for e in ents})
    gs = [Tensor(np.array(r[id(e)][1])) if id(e) in r else None for e in ents]
    return gs[0] if um else gs


# ---------------------------------------------------------------- criação
def tensor(d, requires_grad=False, dtype=None): return Tensor(np.array(_arr(d, dtype)), requires_grad)
def from_numpy(a): return Tensor(a)
def _forma(s): return tuple(s[0]) if len(s) == 1 and isinstance(s[0], (tuple, list)) else s
def zeros(*s, requires_grad=False, dtype=np.float32): return Tensor(np.zeros(_forma(s), dtype), requires_grad)
def ones(*s, requires_grad=False, dtype=np.float32): return Tensor(np.ones(_forma(s), dtype), requires_grad)
def full(s, v, dtype=np.float32): return Tensor(np.full(s, v, dtype))
def randn(*s, requires_grad=False): return Tensor(_gerador.standard_normal(_forma(s), np.float32), requires_grad)
def rand(*s, requires_grad=False): return Tensor(_gerador.random(_forma(s), np.float32), requires_grad)
def randint(lo, hi, s): return Tensor(_gerador.integers(lo, hi, s))
def randperm(n): return Tensor(_gerador.permutation(n))
def arange(*a, dtype=None): return Tensor(np.arange(*a, dtype=dtype))
def linspace(a, b, n): return Tensor(np.linspace(a, b, n, dtype=np.float32))
def eye(n): return Tensor(np.eye(n, dtype=np.float32))
def zeros_like(t): return Tensor(np.zeros_like(_arr(t)))
def ones_like(t): return Tensor(np.ones_like(_arr(t)))


# ---------------------------------------------------------------- operações
def _par(a, b):
    """Transforma números soltos em tensores do mesmo tipo do outro lado."""
    ta, tb = isinstance(a, Tensor), isinstance(b, Tensor)
    if ta and tb:
        return a, b
    if ta:
        n = np.asarray(b)
        return a, Tensor(n.astype(a.dtype) if a.dtype.kind == "f" or n.dtype.kind != "f" else n)
    b2, a2 = _par(b, a)
    return a2, b2


def add(a, b):
    a, b = _par(a, b)
    return _op(K.binario(0, a.data, b.data), (a, b), lambda g: (_encolher(g, a.shape), _encolher(g, b.shape)))


def sub(a, b):
    a, b = _par(a, b)
    return _op(K.binario(1, a.data, b.data), (a, b), lambda g: (_encolher(g, a.shape), _encolher(-g, b.shape) if b.requires_grad else None))


def mul(a, b):
    a, b = _par(a, b)
    return _op(K.binario(2, a.data, b.data), (a, b), lambda g: (
        _encolher(K.binario(2, g, b.data), a.shape) if a.requires_grad else None,
        _encolher(K.binario(2, g, a.data), b.shape) if b.requires_grad else None))


def div(a, b):
    a, b = _par(a, b)
    r = K.binario(3, a.data, b.data)
    return _op(r, (a, b), lambda g: (
        _encolher(K.binario(3, g, b.data), a.shape) if a.requires_grad else None,
        _encolher(-K.binario(3, K.binario(2, g, r), b.data), b.shape) if b.requires_grad else None))


def pow(a, p):
    if isinstance(p, Tensor):
        return exp(log(a) * p)
    if p == 2:
        return mul(a, a)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.power(a.data, np.asarray(p, a.dtype))
    return _op(r, (a,), lambda g: (g * np.asarray(p, a.dtype) * np.power(a.data, np.asarray(p - 1, a.dtype)),))


def _un(cod, f_np, x, volta):
    d = K.unario(cod, x.data) if x.dtype == np.float32 else f_np(x.data)
    return _op(d, (x,), lambda g: (volta(g, d),))


def exp(x): return _un(0, np.exp, x, lambda g, y: K.binario(2, g, y))
def log(x):
    def np_log(a):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(a)
    return _un(1, np_log, x, lambda g, y: K.binario(3, g, x.data))
def sqrt(x): return _un(9, np.sqrt, x, lambda g, y: g * 0.5 / np.maximum(y, 1e-12))
def tanh(x): return _un(2, np.tanh, x, lambda g, y: g * (1 - y * y))
def sigmoid(x): return _un(3, lambda a: 1 / (1 + np.exp(-a)), x, lambda g, y: g * (y * (1 - y)))
def abs(x): return _un(10, np.abs, x, lambda g, y: g * np.sign(x.data))
def relu(x): return _un(4, lambda a: np.maximum(a, 0), x, lambda g, y: K.binario(6, g, x.data))
def sin(x): return _op(np.sin(x.data), (x,), lambda g: (g * np.cos(x.data),))
def cos(x): return _op(np.cos(x.data), (x,), lambda g: (-g * np.sin(x.data),))


def leaky_relu(x, a=0.01):
    return _op(K.unario(11, x.data, a), (x,), lambda g: (g * np.where(x.data > 0, np.float32(1), np.float32(a)),))


def gelu(x): return _op(K.unario(5, x.data), (x,), lambda g: (K.binario(2, f32(g), K.unario(6, x.data)),))
def silu(x): return _op(K.unario(7, x.data), (x,), lambda g: (K.binario(2, f32(g), K.unario(8, x.data)),))


def maximum(a, b):
    a, b = _par(a, b)
    return where(a.data >= b.data, a, b)


def minimum(a, b):
    a, b = _par(a, b)
    return where(a.data <= b.data, a, b)


def where(c, a, b):
    a, b = _par(a, b)
    c = _arr(c).astype(bool)
    return _op(np.where(c, a.data, b.data), (a, b), lambda g: (_encolher(np.where(c, g, 0).astype(g.dtype), a.shape), _encolher(np.where(c, 0, g).astype(g.dtype), b.shape)))


def matmul(a, b):
    a, b = _par(a, b)
    if a.dtype == np.int8 and b.dtype == np.int8 and a.ndim == b.ndim == 2:
        return Tensor(K.mm_int8(a.data, b.data))
    if a.ndim == 1 or b.ndim == 1:
        r = matmul(a.reshape(1, -1) if a.ndim == 1 else a, b.reshape(-1, 1) if b.ndim == 1 else b)
        s = list(r.shape)
        if b.ndim == 1: s.pop(-1)
        if a.ndim == 1: s.pop(-1 if b.ndim == 1 else -2)
        return r.reshape(tuple(s))
    if a.dtype != np.float32 or b.dtype != np.float32:
        return _op(a.data @ b.data, (a, b), lambda g: (_encolher(g @ np.swapaxes(b.data, -1, -2), a.shape), _encolher(np.swapaxes(a.data, -1, -2) @ g, b.shape)))
    mot = estado.motor
    if b.ndim == 2:  # lote · matriz: vira uma conta só
        A, fim = a.data.reshape(-1, a.shape[-1]), a.shape[:-1] + (b.shape[-1],)

        def volta(g):
            G = g.reshape(-1, g.shape[-1])
            s = K.semente_estocastica() if mot >= 0 else 0
            return (K.mm(G, b.data, tb=True, motor=mot, sa=s).reshape(a.shape) if a.requires_grad else None,
                    K.mm(A, G, ta=True, motor=mot, sb=s) if b.requires_grad else None)
        return _op(K.mm(A, b.data, motor=mot).reshape(fim), (a, b), volta)
    lote = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    A = np.broadcast_to(a.data, lote + a.shape[-2:]).reshape((-1,) + a.shape[-2:])
    B = np.broadcast_to(b.data, lote + b.shape[-2:]).reshape((-1,) + b.shape[-2:])

    def volta(g):
        G = g.reshape((-1,) + g.shape[-2:])
        s = K.semente_estocastica() if mot >= 0 else 0
        return (_encolher(K.mm(G, B, tb=True, motor=mot, sa=s).reshape(lote + a.shape[-2:]), a.shape) if a.requires_grad else None,
                _encolher(K.mm(A, G, ta=True, motor=mot, sb=s).reshape(lote + b.shape[-2:]), b.shape) if b.requires_grad else None)
    c = K.mm(A, B, motor=mot)
    return _op(c.reshape(lote + c.shape[-2:]), (a, b), volta)


def cat(ts, dim=0):
    ts = list(ts)
    cortes = np.cumsum([t.shape[dim] for t in ts])[:-1]
    return _op(np.concatenate([t.data for t in ts], dim), tuple(ts), lambda g: tuple(np.ascontiguousarray(p) for p in np.split(g, cortes, dim)))


concat = cat


def stack(ts, dim=0): return cat([t.unsqueeze(dim) for t in ts], dim)


def split(t, n, dim=0):
    r = []
    for i in range(0, t.shape[dim], n):
        c = [slice(None)] * t.ndim
        c[dim] = slice(i, i + n)
        r.append(t[tuple(c)])
    return tuple(r)


def chunk(t, n, dim=0): return split(t, -(-t.shape[dim] // n), dim)
def tril(t): return _op(np.tril(t.data), (t,), lambda g: (np.tril(g),))
def triu(t, k=0): return _op(np.triu(t.data, k), (t,), lambda g: (np.triu(g, k),))
def masked_fill(t, m, v): return where(m, v, t)


def topk(t, k):
    """(valores, índices) dos k maiores no último eixo, em ordem decrescente."""
    i = np.argsort(-t.data, axis=-1, kind="stable")[..., :k]
    return Tensor(np.take_along_axis(t.data, i, -1)), Tensor(i)


def multinomial(p, n=1):
    """Sorteia índices segundo as probabilidades do último eixo."""
    c = np.cumsum(_arr(p).astype(np.float64), -1)
    u = _gerador.random(c.shape[:-1] + (n,)) * c[..., -1:]
    return Tensor(np.minimum((c[..., None, :] <= u[..., None]).sum(-1), c.shape[-1] - 1))


for _n in "exp log sqrt tanh sigmoid abs relu gelu silu matmul masked_fill split chunk topk".split():
    setattr(Tensor, _n, globals()[_n])

__all__ = [_n for _n, _v in list(globals().items()) if not _n.startswith("_") and getattr(_v, "__module__", None) == __name__]

"""Camadas (estilo torch.nn)."""
from collections import OrderedDict
import math
import numpy as np
from . import functional as F, autograd as T
from .autograd import Tensor


class Parameter(Tensor):
    def __init__(self, data, requires_grad=True):
        super().__init__(data, requires_grad)


class Module:
    def __init__(self):
        object.__setattr__(self, "_buffers", OrderedDict())
        self.training = True

    def __call__(self, *a, **k): return self.forward(*a, **k)
    def forward(self, *a, **k): raise NotImplementedError(f"{type(self).__name__} precisa definir forward()")

    def register_buffer(self, nome, v):
        self._buffers[nome] = v if isinstance(v, Tensor) else Tensor(v)
        object.__setattr__(self, nome, self._buffers[nome])

    def _filhos(self):
        for k, v in self.__dict__.items():
            if isinstance(v, (Module, Parameter)):
                yield k, v

    def named_children(self): return ((k, v) for k, v in self._filhos() if isinstance(v, Module))
    def children(self): return (v for _, v in self.named_children())

    def named_modules(self, prefixo=""):
        yield prefixo, self
        for k, v in self.named_children():
            yield from v.named_modules(f"{prefixo}.{k}" if prefixo else k)

    def modules(self): return (m for _, m in self.named_modules())

    def named_parameters(self, prefixo="", _vistos=None):
        vistos = set() if _vistos is None else _vistos
        for k, v in self._filhos():
            nome = f"{prefixo}.{k}" if prefixo else k
            if isinstance(v, Parameter):
                if id(v) not in vistos:
                    vistos.add(id(v))
                    yield nome, v
            else:
                yield from v.named_parameters(nome, vistos)

    def parameters(self): return (p for _, p in self.named_parameters())
    def num_params(self): return sum(p.numel() for p in self.parameters())

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def train(self, modo=True):
        for m in self.modules():
            m.training = modo
        return self

    def eval(self): return self.train(False)

    def apply(self, f):
        for m in self.modules():
            f(m)
        return self

    def requires_grad_(self, v=True):
        for p in self.parameters():
            p.requires_grad = v
        return self

    def state_dict(self):
        """Nomes iguais aos do PyTorch: dá para trocar pesos por .safetensors."""
        d = OrderedDict((n, p.data) for n, p in self.named_parameters())
        for n, m in self.named_modules():
            for k, b in m._buffers.items():
                d[f"{n}.{k}" if n else k] = b.data
        return d

    def load_state_dict(self, d, strict=True):
        meu = self.state_dict()
        falta, sobra = [k for k in meu if k not in d], [k for k in d if k not in meu]
        if strict and (falta or sobra):
            raise KeyError(f"pesos não combinam com o modelo. Faltam: {falta[:5]}; sobram: {sobra[:5]}")
        for k, v in meu.items():
            if k in d:
                n = np.asarray(d[k].data if isinstance(d[k], Tensor) else d[k])
                if n.shape != v.shape:
                    raise ValueError(f"{k}: o modelo tem forma {v.shape}, o arquivo tem {n.shape}")
                v[...] = n
        return self

    def extra_repr(self): return ""

    def __repr__(self):
        f = [f"  ({k}): " + repr(v).replace("\n", "\n  ") for k, v in self.named_children()]
        return f"{type(self).__name__}({self.extra_repr()}" + ("\n" + "\n".join(f) + "\n" if f else "") + ")"


class Sequential(Module):
    def __init__(self, *ms):
        super().__init__()
        for i, m in enumerate(ms):
            setattr(self, str(i), m)

    def _lista(self): return list(self.children())
    def forward(self, x):
        for m in self._lista():
            x = m(x)
        return x

    def __len__(self): return len(self._lista())
    def __getitem__(self, i): return Sequential(*self._lista()[i]) if isinstance(i, slice) else self._lista()[i]
    def __iter__(self): return iter(self._lista())
    def append(self, m): setattr(self, str(len(self)), m); return self


class ModuleList(Sequential):
    def __init__(self, ms=()): super().__init__(*ms)
    def forward(self, *_): raise NotImplementedError("ModuleList não tem forward: percorra as camadas com um for")


def _uniforme(forma, lim): return T.gerador().uniform(-lim, lim, forma).astype(np.float32)


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        lim = 1 / math.sqrt(in_features)
        self.weight = Parameter(_uniforme((out_features, in_features), lim))
        self.bias = Parameter(_uniforme((out_features,), lim)) if bias else None

    def forward(self, x): return F.linear(x, self.weight, self.bias)
    def extra_repr(self): return f"{self.in_features}, {self.out_features}" + ("" if self.bias is not None else ", bias=False")


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super().__init__()
        kh, kw = kernel_size if isinstance(kernel_size, (tuple, list)) else (kernel_size, kernel_size)
        if in_channels % groups or out_channels % groups:
            raise ValueError("os canais precisam ser múltiplos de groups")
        self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, groups
        self.in_channels, self.out_channels, self.kernel_size = in_channels, out_channels, (kh, kw)
        lim = 1 / math.sqrt(in_channels // groups * kh * kw)
        self.weight = Parameter(_uniforme((out_channels, in_channels // groups, kh, kw), lim))
        self.bias = Parameter(_uniforme((out_channels,), lim)) if bias else None

    def forward(self, x): return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
    def extra_repr(self): return f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"


class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = Parameter(T.gerador().standard_normal((num_embeddings, embedding_dim), np.float32))

    def forward(self, i): return F.embedding(i, self.weight)
    def extra_repr(self): return f"{self.weight.shape[0]}, {self.weight.shape[1]}"


class LayerNorm(Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = Parameter(np.ones(normalized_shape, np.float32))
        self.bias = Parameter(np.zeros(normalized_shape, np.float32))

    def forward(self, x): return F.layer_norm(x, self.weight, self.bias, self.eps)


class RMSNorm(Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps, self.weight = eps, Parameter(np.ones(dim, np.float32))

    def forward(self, x): return x / ((x * x).mean(-1, keepdim=True) + self.eps).sqrt() * self.weight


class _BatchNorm(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = Parameter(np.ones(num_features, np.float32))
        self.bias = Parameter(np.zeros(num_features, np.float32))
        self.register_buffer("running_mean", np.zeros(num_features, np.float32))
        self.register_buffer("running_var", np.ones(num_features, np.float32))

    def forward(self, x):
        eixos = (0,) + tuple(range(2, x.ndim))
        f = (1, -1) + (1,) * (x.ndim - 2)
        w, b = self.weight, self.bias
        if self.training:
            n = x.data.size // x.shape[1]
            if n < 2:
                raise ValueError("BatchNorm no treino precisa de mais de um valor por canal (lote > 1)")
            X = x.data
            m, v = X.mean(eixos, keepdims=True), X.var(eixos, keepdims=True)
            k = self.momentum
            self.running_mean.data[...] = (1 - k) * self.running_mean.data + k * m.reshape(-1)
            self.running_var.data[...] = (1 - k) * self.running_var.data + k * v.reshape(-1) * n / (n - 1)
            inv = (1 / np.sqrt(v + self.eps)).astype(np.float32)
            z = (X - m) * inv
            y = z * w.data.reshape(f) + b.data.reshape(f)

            def volta(g):
                gz = g * w.data.reshape(f)
                gx = inv * (gz - gz.mean(eixos, keepdims=True) - z * (gz * z).mean(eixos, keepdims=True)) if x.requires_grad else None
                return gx, (g * z).sum(eixos), g.sum(eixos)
            return T._op(y.astype(np.float32), (x, w, b), volta)
        inv = 1 / np.sqrt(self.running_var.data + self.eps)
        return (x - self.running_mean.data.reshape(f)) * inv.reshape(f) * w.reshape(f) + b.reshape(f)


class BatchNorm1d(_BatchNorm): pass
class BatchNorm2d(_BatchNorm): pass


class Dropout(Module):
    def __init__(self, p=0.5): super().__init__(); self.p = p
    def forward(self, x): return F.dropout(x, self.p, self.training)


class _Fn(Module):
    f = None
    def forward(self, x): return type(self).f(x)


class ReLU(_Fn): f = staticmethod(F.relu)
class GELU(_Fn): f = staticmethod(F.gelu)
class SiLU(_Fn): f = staticmethod(F.silu)
class Tanh(_Fn): f = staticmethod(F.tanh)
class Sigmoid(_Fn): f = staticmethod(F.sigmoid)
class Softmax(Module):
    def __init__(self, dim=-1): super().__init__(); self.dim = dim
    def forward(self, x): return F.softmax(x, self.dim)
class LeakyReLU(Module):
    def __init__(self, negative_slope=0.01): super().__init__(); self.a = negative_slope
    def forward(self, x): return F.leaky_relu(x, self.a)
class Flatten(Module):
    def forward(self, x): return x.reshape(x.shape[0], -1)
class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0): super().__init__(); self.a = (kernel_size, stride, padding)
    def forward(self, x): return F.max_pool2d(x, *self.a)
class AvgPool2d(Module):
    def __init__(self, kernel_size): super().__init__(); self.k = kernel_size
    def forward(self, x): return F.avg_pool2d(x, self.k)
class AdaptiveAvgPool2d(Module):
    def __init__(self, output_size=1): super().__init__(); self.o = output_size
    def forward(self, x): return F.adaptive_avg_pool2d(x, self.o)


class MultiheadAttention(Module):
    """Autoatenção (ou atenção cruzada, passando `contexto`). Entrada: (lote, tempo, dim)."""
    def __init__(self, embed_dim, num_heads, dropout=0.0, bias=True):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim precisa ser múltiplo de num_heads")
        self.h, self.p = num_heads, dropout
        self.q_proj, self.k_proj, self.v_proj = (Linear(embed_dim, embed_dim, bias) for _ in range(3))
        self.out_proj = Linear(embed_dim, embed_dim, bias)

    def forward(self, x, contexto=None, attn_mask=None, is_causal=False):
        c = x if contexto is None else contexto
        sep = lambda t: t.reshape(t.shape[0], t.shape[1], self.h, -1).permute(0, 2, 1, 3)
        y = F.scaled_dot_product_attention(sep(self.q_proj(x)), sep(self.k_proj(c)), sep(self.v_proj(c)), attn_mask, is_causal, self.p, self.training)
        return self.out_proj(y.permute(0, 2, 1, 3).reshape(x.shape))


class TransformerBlock(Module):
    def __init__(self, dim, heads, mult=4, dropout=0.0, causal=True):
        super().__init__()
        self.causal = causal
        self.ln1, self.attn = LayerNorm(dim), MultiheadAttention(dim, heads, dropout)
        self.ln2, self.mlp = LayerNorm(dim), Sequential(Linear(dim, dim * mult), GELU(), Linear(dim * mult, dim), Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x), is_causal=self.causal)
        return x + self.mlp(self.ln2(x))


class MiniGPT(Module):
    """Modelo de linguagem pequeno, do tamanho que a placa aguenta treinar."""
    def __init__(self, vocab, dim=64, camadas=2, heads=4, contexto=64, dropout=0.0):
        super().__init__()
        self.contexto = contexto
        self.tok, self.pos = Embedding(vocab, dim), Embedding(contexto, dim)
        for e in (self.tok, self.pos):
            e.weight.data *= 0.02
        self.blocos = Sequential(*[TransformerBlock(dim, heads, dropout=dropout) for _ in range(camadas)])
        self.ln, self.saida = LayerNorm(dim), Linear(dim, vocab, bias=False)

    def forward(self, i):
        n = i.shape[1]
        if n > self.contexto:
            raise ValueError(f"texto de {n} tokens é maior que o contexto ({self.contexto})")
        return self.saida(self.ln(self.blocos(self.tok(i) + self.pos(np.arange(n)))))

    def generate(self, i, novos, temperatura=1.0, top_k=None):
        i = T._arr(i).astype(np.int64)
        modo = self.training
        self.eval()
        try:
            with T.no_grad():
                for _ in range(novos):
                    p = self(Tensor(i[:, -self.contexto:])).data[:, -1]
                    if temperatura <= 0:
                        prox = p.argmax(-1)[:, None]
                    else:
                        p = p / temperatura
                        if top_k:
                            p = np.where(p < np.sort(p, -1)[:, [-min(top_k, p.shape[-1])]], -np.inf, p)
                        prox = T.multinomial(F.softmax(Tensor(p))).data
                    i = np.concatenate([i, prox], 1)
        finally:
            self.train(modo)
        return Tensor(i)


class _RNN(Module):
    portas = 1

    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True):
        super().__init__()
        if not batch_first:
            raise NotImplementedError("use entradas (lote, tempo, dim): batch_first=True")
        self.hidden_size, self.num_layers = hidden_size, num_layers
        for c in range(num_layers):
            e = input_size if c == 0 else hidden_size
            setattr(self, f"ih_l{c}", Linear(e, hidden_size * self.portas))
            setattr(self, f"hh_l{c}", Linear(hidden_size, hidden_size * self.portas))

    def _zero(self, x): return Tensor(np.zeros((x.shape[0], self.hidden_size), np.float32))

    def forward(self, x, estado=None):
        finais = []
        for c in range(self.num_layers):
            ih, hh = getattr(self, f"ih_l{c}"), getattr(self, f"hh_l{c}")
            s = self._inicio(x) if estado is None else self._abrir(estado, c)
            X, saidas = ih(x), []
            for t in range(x.shape[1]):
                s = self._passo(X[:, t], hh, s)
                saidas.append(s[0])
            x = T.stack(saidas, 1)
            finais.append(s)
        return x, self._fechar(finais)

    def _inicio(self, x): return (self._zero(x),)
    def _abrir(self, e, c): return (e[c],)
    def _fechar(self, f): return T.stack([s[0] for s in f])


class RNN(_RNN):
    def _passo(self, xi, hh, s): return ((xi + hh(s[0])).tanh(),)


class GRU(_RNN):
    portas = 3

    def _passo(self, xi, hh, s):
        a, b, n = xi, hh(s[0]), self.hidden_size
        r, z = (a[:, :n] + b[:, :n]).sigmoid(), (a[:, n:2 * n] + b[:, n:2 * n]).sigmoid()
        h = (a[:, 2 * n:] + r * b[:, 2 * n:]).tanh()
        return ((1 - z) * h + z * s[0],)


class LSTM(_RNN):
    portas = 4

    def _inicio(self, x): return (self._zero(x), self._zero(x))
    def _abrir(self, e, c): return (e[0][c], e[1][c])
    def _fechar(self, f): return T.stack([s[0] for s in f]), T.stack([s[1] for s in f])

    def _passo(self, xi, hh, s):
        g, n = xi + hh(s[0]), self.hidden_size
        i, f, k, o = g[:, :n].sigmoid(), g[:, n:2 * n].sigmoid(), g[:, 2 * n:3 * n].tanh(), g[:, 3 * n:].sigmoid()
        c = f * s[1] + i * k
        return o * c.tanh(), c


class CrossEntropyLoss(Module):
    def __init__(self, ignore_index=-100, label_smoothing=0.0): super().__init__(); self.a = (ignore_index, label_smoothing)
    def forward(self, x, y): return F.cross_entropy(x, y, *self.a)
class MSELoss(_Fn):
    def forward(self, x, y): return F.mse_loss(x, y)
class L1Loss(_Fn):
    def forward(self, x, y): return F.l1_loss(x, y)
class HuberLoss(_Fn):
    def forward(self, x, y): return F.huber_loss(x, y)
class BCEWithLogitsLoss(_Fn):
    def forward(self, x, y): return F.binary_cross_entropy_with_logits(x, y)
class BCELoss(_Fn):
    def forward(self, x, y): return F.binary_cross_entropy(x, y)


functional = F

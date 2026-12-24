"""Otimizadores (as contas rodam no núcleo Rust, uma passada só pela memória)."""
import math
import numpy as np
from .nucleo import L, ptr
from .autograd import Tensor


class Optimizer:
    def __init__(self, params, lr):
        self.params = [p for p in params]
        if not self.params:
            raise ValueError("o otimizador recebeu uma lista vazia de parâmetros")
        if not all(isinstance(p, Tensor) for p in self.params):
            raise TypeError("passe modelo.parameters() para o otimizador")
        self.lr, self.t, self.estado = lr, 0, {}

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def _vet(self, i, nome):
        """Memória do otimizador para o parâmetro i; recomeça do zero se ele mudou de tamanho."""
        a = self.estado.get((i, nome))
        if a is None or a.shape != self.params[i].shape:
            a = self.estado[(i, nome)] = np.zeros(self.params[i].shape, np.float32)
        return a

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None or p.data.size == 0:
                continue
            if not p.data.flags.c_contiguous:
                p.data = np.ascontiguousarray(p.data)
            self._um(i, p, np.ascontiguousarray(p.grad.data, np.float32))

    def state_dict(self):
        return {"t": self.t, "lr": self.lr, **{f"{i}.{n}": v for (i, n), v in self.estado.items()}}

    def load_state_dict(self, d):
        self.t, self.lr = int(d["t"]), float(d["lr"])
        self.estado = {(int(k.split(".")[0]), k.split(".")[1]): np.array(v, np.float32) for k, v in d.items() if k not in ("t", "lr")}


class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0, nesterov=False):
        super().__init__(params, lr)
        self.m, self.wd, self.nesterov = momentum, weight_decay, nesterov

    def _um(self, i, p, g):
        v = ptr(self._vet(i, "v")) if self.m else None
        L.af_sgd(g.size, ptr(p.data), ptr(g), v, self.lr, self.m, self.wd, self.nesterov)


class Adam(Optimizer):
    desacoplado = False

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr)
        self.betas, self.eps, self.wd = betas, eps, weight_decay

    def _um(self, i, p, g):
        b1, b2 = self.betas
        l2, dec = (0.0, self.wd) if self.desacoplado else (self.wd, 0.0)
        L.af_adam(g.size, ptr(p.data), ptr(g), ptr(self._vet(i, "m")), ptr(self._vet(i, "v")), self.lr, b1, b2, self.eps, l2, dec, 1 / (1 - b1 ** self.t), 1 / (1 - b2 ** self.t))


class AdamW(Adam):
    desacoplado = True

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr, betas, eps, weight_decay)


class RMSprop(Optimizer):
    def __init__(self, params, lr=0.01, alpha=0.99, eps=1e-8):
        super().__init__(params, lr)
        self.a, self.eps = alpha, eps

    def _um(self, i, p, g):
        v = self._vet(i, "v")
        v *= self.a
        v += (1 - self.a) * g * g
        p.data -= self.lr * g / (np.sqrt(v) + self.eps)


def clip_grad_norm_(params, max_norm):
    """Limita o tamanho total do gradiente. Devolve o tamanho antes do corte."""
    params = list(params)
    gs = [np.ascontiguousarray(p.grad.data) for p in params if p.grad is not None]
    n = math.sqrt(sum(L.af_sum(g.size, ptr(g), 1) for g in gs))
    if n > max_norm:
        for p in params:
            if p.grad is not None:
                p.grad.data *= max_norm / (n + 1e-6)
    return n


class _Agenda:
    def __init__(self, opt): self.opt, self.base, self.n = opt, opt.lr, 0; opt.lr = self.valor(0)
    def step(self): self.n += 1; self.opt.lr = self.valor(self.n)


class StepLR(_Agenda):
    def __init__(self, opt, step_size, gamma=0.1): self.s, self.g = step_size, gamma; super().__init__(opt)
    def valor(self, n): return self.base * self.g ** (n // self.s)


class CosineAnnealingLR(_Agenda):
    def __init__(self, opt, T_max, eta_min=0.0, aquecimento=0): self.T, self.mn, self.aq = T_max, eta_min, aquecimento; super().__init__(opt)

    def valor(self, n):
        if n < self.aq:
            return self.base * (n + 1) / self.aq
        x = min((n - self.aq) / max(self.T - self.aq, 1), 1)
        return self.mn + (self.base - self.mn) * 0.5 * (1 + math.cos(math.pi * x))

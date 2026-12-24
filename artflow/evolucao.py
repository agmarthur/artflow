"""Redes que mudam de tamanho durante o treino, sem recomeçar."""
import numpy as np
from . import autograd as T
from .nn import Linear


def _par_ok(a, b):
    if not (isinstance(a, Linear) and isinstance(b, Linear)) or a.out_features != b.in_features:
        raise ValueError("passe duas camadas Linear seguidas (com ReLU, GELU, etc. entre elas)")


def crescer(a, b, novos, ruido=0.01):
    """Coloca `novos` neurônios entre as camadas a e b sem mudar o que a rede calcula.

    Cada neurônio novo é cópia de um existente, e os dois dividem o peso de saída. O `ruido` faz
    as cópias aprenderem coisas diferentes depois (com ruido=0 a saída fica idêntica).
    """
    _par_ok(a, b)
    g = T.gerador()
    q = g.integers(0, a.out_features, novos)
    vezes = np.bincount(q, minlength=a.out_features) + 1
    w = b.weight.data / vezes[None, :].astype(np.float32)
    extra = a.weight.data[q]
    if ruido:
        extra = extra + g.standard_normal(extra.shape, np.float32) * ruido * (np.abs(extra).mean() + 1e-8)
    b.weight.data = np.ascontiguousarray(np.concatenate([w, w[:, q]], 1))
    a.weight.data = np.concatenate([a.weight.data, extra])
    if a.bias is not None:
        a.bias.data = np.concatenate([a.bias.data, a.bias.data[q]])
    a.out_features = b.in_features = a.out_features + novos
    a.weight.grad = b.weight.grad = None
    if a.bias is not None:
        a.bias.grad = None


def podar(a, b, fracao=0.3):
    """Remove de verdade os neurônios menos importantes entre a e b: a rede fica menor e mais rápida.

    Importância = tamanho dos pesos que entram × tamanho dos que saem. Devolve quantos saíram.
    """
    _par_ok(a, b)
    if not 0 <= fracao < 1:
        raise ValueError("fracao vai de 0 até menos de 1")
    n = min(int(a.out_features * fracao), a.out_features - 1)
    imp = np.linalg.norm(a.weight.data, axis=1) * np.linalg.norm(b.weight.data, axis=0)
    fica = np.sort(np.argsort(imp)[n:])
    a.weight.data = np.ascontiguousarray(a.weight.data[fica])
    b.weight.data = np.ascontiguousarray(b.weight.data[:, fica])
    a.weight.grad = b.weight.grad = None
    if a.bias is not None:
        a.bias.data, a.bias.grad = a.bias.data[fica], None
    a.out_features = b.in_features = len(fica)
    return n

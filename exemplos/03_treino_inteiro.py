"""Treino sem nenhum número float: nem na ida, nem na volta, nem nos pesos."""
import time
import numpy as np
import artflow as af
from artflow import inteiro as I

x, y, xt, yt = af.data.mnist(treino=12000, teste=2000)
x, xt = x.reshape(-1, 784), xt.reshape(-1, 784)          # continua uint8

af.manual_seed(0)
rede = I.Sequential(I.Linear(784, 256), I.ReLU(), I.Linear(256, 10))
sorteio = np.random.default_rng(0)
for epoca in range(3):
    t, ordem = time.time(), sorteio.permutation(len(x))
    for b in range(0, len(x), 128):
        i = ordem[b:b + 128]
        perda = rede.treinar_lote(x[i], y[i], lr=(1, 4 + epoca))   # taxa = 1/16, 1/32, 1/64
    print(f"[inteiro] época {epoca + 1}: perda {perda}/1024, acerto {rede.acuracia(xt, yt):.1%}, {time.time() - t:.1f}s")

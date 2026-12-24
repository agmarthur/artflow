"""Um GPT minúsculo que aprende a escrever letra por letra. Uso: python3 05_mini_gpt.py [texto.txt]"""
import sys, time
import numpy as np
import artflow as af
from artflow.nn import functional as F

texto = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else "a placa laranja aprende a escrever. o vetor soma, a matriz multiplica, e a rede aprende. " * 30
letras = sorted(set(texto))
dados = np.array([letras.index(c) for c in texto])

af.manual_seed(0)
modelo = af.nn.MiniGPT(len(letras), dim=64, camadas=2, heads=4, contexto=48)
otimizador = af.optim.AdamW(modelo.parameters(), lr=3e-3)
print(f"{modelo.num_params():,} parâmetros")
sorteio, t = np.random.default_rng(0), time.time()
for passo in range(151):
    i = sorteio.integers(0, len(dados) - 49, 16)
    lote = np.stack([dados[k:k + 49] for k in i])
    perda = F.cross_entropy(modelo(af.Tensor(lote[:, :-1])).reshape(-1, len(letras)), lote[:, 1:].reshape(-1))
    otimizador.zero_grad()
    perda.backward()
    otimizador.step()
    if passo % 50 == 0:
        print(f"passo {passo}: perda {perda.item():.3f}, {time.time() - t:.0f}s")
saida = modelo.generate([[letras.index(c) for c in texto[:5]]], 80, temperatura=0.5)
print("".join(letras[i] for i in saida.data[0]))

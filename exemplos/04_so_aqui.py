"""Funções feitas para esta placa. Rode, aperte Ctrl+C no meio e rode de novo: ele continua."""
import artflow as af
from artflow import nn, optim
from artflow.nn import functional as F

af.modo_noite()                                   # 2 núcleos, metade do tempo parado, até 60 °C
x, y, _, _ = af.data.mnist(treino=4000, teste=1)
x = x.reshape(-1, 784).astype("float32") / 255

af.manual_seed(0)
a, b = nn.Linear(784, 64), nn.Linear(64, 10)
modelo = nn.Sequential(a, nn.ReLU(), b)
af.vai_caber(modelo, x[:1], lote=64)              # confere a RAM antes de começar
otimizador = optim.Adam(modelo.parameters(), lr=1e-3)
seguro = af.TreinoSeguro("treino_seguro", modelo, otimizador, a_cada=5)
tempo = af.MaquinaDoTempo(modelo, otimizador)
print("continuando do passo" if seguro.retomado else "começando no passo", seguro.passo)

for passo, (xb, yb) in seguro.lotes(af.data.DataLoader(af.data.TensorDataset(x, y), 64, shuffle=True, semente=1), epocas=10):
    with af.precisao("int8"):
        perda = F.cross_entropy(modelo(xb), yb)
        otimizador.zero_grad()
        perda.backward()
    if tempo.ok(perda):                           # se a perda explodir, volta sozinho
        otimizador.step()
    seguro.registrar(perda=perda.item())
    if passo % 100 == 0:
        print(f"passo {passo}: perda {perda.item():.3f}  {af.situacao()}")

af.crescer(a, b, 32)                              # +32 neurônios sem perder o que aprendeu
print("cresceu para", a.out_features, "- perda", F.cross_entropy(modelo(af.Tensor(x)), y).item())
af.podar(a, b, 0.25)                              # tira 25% dos neurônios menos úteis
print("podado para", a.out_features, "- perda", F.cross_entropy(modelo(af.Tensor(x)), y).item())

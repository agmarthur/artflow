"""MNIST no estilo PyTorch. Uso: python3 01_estilo_pytorch.py [float32|int8]"""
import sys, time
import artflow as af
from artflow import nn, optim
from artflow.nn import functional as F

precisao = sys.argv[1] if len(sys.argv) > 1 else "int8"
x, y, xt, yt = af.data.mnist(treino=12000, teste=2000)
x, xt = x.reshape(-1, 784).astype("float32") / 255, xt.reshape(-1, 784).astype("float32") / 255

af.manual_seed(0)
modelo = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
otimizador = optim.Adam(modelo.parameters(), lr=1e-3)
carregador = af.data.DataLoader(af.data.TensorDataset(x, y), batch_size=128, shuffle=True)

for epoca in range(3):
    t = time.time()
    for xb, yb in carregador:
        otimizador.zero_grad()
        with af.precisao(precisao):              # as contas grandes vão para a IME
            perda = F.cross_entropy(modelo(xb), yb)
            perda.backward()
        otimizador.step()
    with af.no_grad():
        acerto = (modelo(af.Tensor(xt)).argmax(1) == yt).data.mean()
    print(f"[{precisao}] época {epoca + 1}: perda {perda.item():.3f}, acerto {acerto:.1%}, {time.time() - t:.1f}s")
af.save(modelo, "mnist.safetensors")             # formato .safetensors, o mesmo do PyTorch

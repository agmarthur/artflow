# ArtFlow

Biblioteca de redes neurais para a **Orange Pi RV2** (SpacemiT K1). Você programa em Python, no estilo
do PyTorch ou do Keras, e as contas rodam num núcleo em **Rust** com vetor (RVV 1.0), matriz (IME) e vários núcleos.

```python
import artflow as af
from artflow import nn, optim
from artflow.nn import functional as F

modelo = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
otimizador = optim.Adam(modelo.parameters(), lr=1e-3)

with af.precisao("int8"):                 # sem isto, treina em float32
    perda = F.cross_entropy(modelo(x), y)
    perda.backward()
otimizador.step()
```

Precisa só de Python 3 e NumPy. Para usar em qualquer pasta: `./instalar.sh` (desfaz com `./instalar.sh remover`).

## Três jeitos de treinar

| Jeito | Como liga | O que é int |
|---|---|---|
| float32 | padrão | nada; usa RVV |
| int8 | `with af.precisao("int8"):` ou `compile(precision="int8")` | as multiplicações, na ida e na volta; os pesos mestres ficam em float |
| inteiro puro | `af.inteiro.Sequential(...)` | tudo: ida, volta, pesos e atualização |

O motor do int8 pode ser escolhido: `af.precisao("int8", "ime")`, `"rvv"` ou `"ime+rvv"` (os 8 núcleos na mesma conta).
O resultado das contas int8 é idêntico nos três. Na medição daqui, `"ime"` sozinha foi a mais rápida.

## Medido nesta placa

4 núcleos; o clock varia sozinho entre 0,8 e 1,8 GHz, então os números oscilam de uma rodada para outra.

| Passo de treino | float32 | int8 RVV | int8 IME | inteiro puro |
|---|---|---|---|---|
| 784-256-10, lote 128 | 20,3 ms | 21,9 ms | 14,7 ms | – |
| 784-1024-1024-10, lote 256 | 188,9 ms | 136,1 ms | 77,0 ms | 61,2 ms |
| convolucional pequena, lote 64 | 119 ms | – | 71 ms | – |

MNIST completo, 4 épocas (rodado no PC): float32 97,4%, int8 97,4%, inteiro puro 97,0%, NumPy de referência 97,4%.
Em redes pequenas o int8 não compensa. `af.afinar()` mede a placa e ajusta o limite.

## Só tem aqui

O uso da IME, o freio de temperatura, o treino sem float e a conta de RAM foram feitos para esta placa e não vêm no PyTorch nem
no TensorFlow. Os outros têm parentes lá (o Keras tem `BackupAndRestore`, o PyTorch tem poda por máscara), mas aqui funcionam de
outro jeito: a retomada é exata e a poda encolhe a rede de verdade.


- **`af.protecao(temp_max=70, uso=100, nucleos=4)`**: já vem ligada. Perto da temperatura limite, faz pausas sozinha.
  `af.modo_noite()` é o mais leve; `af.forca_total()` usa os 8 núcleos.
- **`af.TreinoSeguro(pasta, modelo, otimizador)`**: salva de tempos em tempos. Se a placa cair, rode o mesmo script e ele
  continua do passo salvo, com o mesmo resultado que teria sem a queda. Arquivo estragado é ignorado.
- **`af.MaquinaDoTempo(modelo, otimizador)`**: se a perda explode ou vira NaN, volta para a última cópia boa com taxa menor.
- **`af.crescer(a, b, n)`** e **`af.podar(a, b, fracao)`**: aumentam ou diminuem a rede no meio do treino.
- **`af.vai_caber(modelo, exemplo, lote)`**: estima a RAM antes de treinar e diz o maior lote possível.
- **`af.inteiro`**: treino sem nenhum número float.

## O que existe

- **Tensor**: derivação automática, broadcast, fatias, `no_grad`, `grad`, `GradientTape`.
- **`nn`**: Linear, Conv2d (com groups), Embedding, LayerNorm, RMSNorm, BatchNorm, Dropout, MultiheadAttention,
  TransformerBlock, MiniGPT, RNN, GRU, LSTM, pooling, ativações e perdas.
- **`optim`**: SGD, Adam, AdamW, RMSprop, StepLR, CosineAnnealingLR, `clip_grad_norm_`.
- **`keras`**: Sequential, Model, camadas, `compile/fit/evaluate/predict`, EarlyStopping, ModelCheckpoint.
- **`af.save` / `af.load`**: formato `.safetensors`, o mesmo usado com o PyTorch. Linear, Conv2d, Embedding e normas usam os
  mesmos nomes de pesos; LSTM, GRU e atenção usam nomes próprios.

Não existe aqui: placa de vídeo, treino em várias máquinas, derivada de segunda ordem, e boa parte das centenas de funções do
PyTorch e do TensorFlow. É uma biblioteca própria, com o essencial dos dois.

## Exemplos

Na pasta `exemplos/`: `01_estilo_pytorch.py`, `02_estilo_keras.py`, `03_treino_inteiro.py`, `04_so_aqui.py`,
`05_mini_gpt.py` e `medir.py`. Os quatro primeiros usam o MNIST: coloque os quatro
arquivos `*-ubyte.gz` na pasta `data/` deste projeto (ou aponte `ARTFLOW_MNIST` para onde eles estão).

## Testes e compilação

```bash
python3 testes/teste_gradientes.py
```
```bash
python3 testes/teste_int8.py
```
```bash
python3 testes/teste_api.py
```

O núcleo já vem compilado em `artflow/_lib`. Para mexer no Rust, use `nucleo/compilar.sh` **no PC**: ele gera os `.so` da placa
sem compilar nada nela. Precisa do Rust com o alvo `riscv64gc-unknown-linux-musl`.

Só os núcleos 0 a 3 do K1 têm IME. Nos outros, o Linux da placa move a conta escondido para um que tem, por isso a biblioteca
mede em qual núcleo a instrução rodou. Variáveis para forçar outro caminho: `ARTFLOW_SEM_IME=1`, `ARTFLOW_SEM_RVV=1`,
`ARTFLOW_SEM_PROTECAO=1`.

## Licença

[MIT](LICENSE): pode usar, modificar e distribuir, mantendo o aviso de autoria.

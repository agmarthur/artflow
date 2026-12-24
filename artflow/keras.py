"""Interface estilo TensorFlow/Keras. As camadas são as mesmas do nn: dá para misturar os dois estilos.

Imagens: por padrão no formato do Keras (N, altura, largura, canais), convertido por dentro.
"""
import math, sys, time
import numpy as np
from . import arquivos, functional as F, nn, optim, autograd as T
from .nucleo import precisao
from .autograd import Tensor, _arr

_ATIV = {None: None, "linear": None, "relu": F.relu, "gelu": F.gelu, "silu": F.silu, "swish": F.silu, "tanh": F.tanh, "sigmoid": F.sigmoid, "softmax": F.softmax}


def _ativ(a):
    if callable(a):
        return a
    if a not in _ATIV:
        raise ValueError(f"ativação desconhecida: {a!r}. Existem: {[k for k in _ATIV if k]}")
    return _ATIV[a]


def _glorot(forma, fi, fo): return nn._uniforme(forma, math.sqrt(6 / (fi + fo)))


class Layer(nn.Module):
    """Camada que cria os pesos ao ver a primeira entrada (build)."""
    def __init__(self, input_shape=None):
        super().__init__()
        self.input_shape, self.built = input_shape, False

    def build(self, forma): pass
    def call(self, x): raise NotImplementedError

    def forward(self, x):
        if not self.built:
            self.build(x.shape)
            self.built = True
        return self.call(x)


class layers:
    Layer = Layer

    class Dense(Layer):
        def __init__(self, units, activation=None, use_bias=True, input_shape=None):
            super().__init__(input_shape)
            self.units, self.act, self.use_bias = units, _ativ(activation), use_bias

        def build(self, f):
            self.weight = nn.Parameter(_glorot((self.units, f[-1]), f[-1], self.units))
            self.bias = nn.Parameter(np.zeros(self.units, np.float32)) if self.use_bias else None

        def call(self, x):
            y = F.linear(x, self.weight, self.bias)
            return self.act(y) if self.act else y

    class Conv2D(Layer):
        def __init__(self, filters, kernel_size, strides=1, padding="valid", activation=None, data_format="channels_last", input_shape=None):
            super().__init__(input_shape)
            self.f, self.k, self.s, self.act, self.fim = filters, kernel_size, strides, _ativ(activation), data_format == "channels_last"
            self.pad = {"valid": 0, "same": "same"}[padding]

        def build(self, f):
            c, k = f[-1] if self.fim else f[1], self.k
            self.weight = nn.Parameter(_glorot((self.f, c, k, k), c * k * k, self.f * k * k))
            self.bias = nn.Parameter(np.zeros(self.f, np.float32))

        def call(self, x):
            y = F.conv2d(x.permute(0, 3, 1, 2) if self.fim else x, self.weight, self.bias, self.s, self.pad)
            y = self.act(y) if self.act else y
            return y.permute(0, 2, 3, 1) if self.fim else y

    class MaxPooling2D(Layer):
        def __init__(self, pool_size=2, strides=None, data_format="channels_last"):
            super().__init__()
            self.a, self.fim = (pool_size, strides), data_format == "channels_last"

        def call(self, x):
            return F.max_pool2d(x.permute(0, 3, 1, 2), *self.a).permute(0, 2, 3, 1) if self.fim else F.max_pool2d(x, *self.a)

    class GlobalAveragePooling2D(Layer):
        def __init__(self, data_format="channels_last"): super().__init__(); self.e = (1, 2) if data_format == "channels_last" else (2, 3)
        def call(self, x): return x.mean(self.e)

    class Flatten(Layer):
        def call(self, x): return x.reshape(x.shape[0], -1)

    class Reshape(Layer):
        def __init__(self, target_shape): super().__init__(); self.f = tuple(target_shape)
        def call(self, x): return x.reshape((x.shape[0],) + self.f)

    class Activation(Layer):
        def __init__(self, activation): super().__init__(); self.act = _ativ(activation)
        def call(self, x): return self.act(x) if self.act else x

    class ReLU(Layer):
        def call(self, x): return F.relu(x)

    class Dropout(Layer):
        def __init__(self, rate): super().__init__(); self.p = rate
        def call(self, x): return F.dropout(x, self.p, self.training)

    class BatchNormalization(Layer):
        def __init__(self, epsilon=1e-3, momentum=0.99): super().__init__(); self.a = (epsilon, 1 - momentum)
        def build(self, f): self.bn = nn.BatchNorm1d(f[-1], *self.a); self.bn.training = self.training
        def call(self, x):
            if x.ndim == 2:
                return self.bn(x)
            return self.bn(x.reshape(-1, x.shape[-1])).reshape(x.shape)

    class LayerNormalization(Layer):
        def __init__(self, epsilon=1e-3): super().__init__(); self.eps = epsilon
        def build(self, f): self.ln = nn.LayerNorm(f[-1], self.eps)
        def call(self, x): return self.ln(x)

    class Embedding(Layer):
        def __init__(self, input_dim, output_dim): super().__init__(); self.d = (input_dim, output_dim)
        def build(self, f): self.weight = nn.Parameter(nn._uniforme(self.d, 0.05))
        def call(self, x): return F.embedding(x, self.weight)

    class LSTM(Layer):
        rede = nn.LSTM
        def __init__(self, units, return_sequences=False): super().__init__(); self.u, self.seq = units, return_sequences
        def build(self, f): self.r = self.rede(f[-1], self.u)
        def call(self, x):
            y = self.r(x)[0]
            return y if self.seq else y[:, -1]

    class GRU(LSTM):
        rede = nn.GRU


# ---------------------------------------------------------------- perdas, métricas, otimizadores
def _sparse_logits(y, p): return F.cross_entropy(p.reshape(-1, p.shape[-1]), _arr(y).reshape(-1))
def _sparse_prob(y, p):
    a = _arr(y).reshape(-1).astype(np.int64)
    q = p.reshape(-1, p.shape[-1]).clip(1e-7, 1.0).log()
    return -q[np.arange(len(a)), a].mean()
def _cat_prob(y, p): return -(Tensor(_arr(y).astype(np.float32)) * p.clip(1e-7, 1.0).log()).sum(-1).mean()
def _al(f): return lambda y, p: f(p, Tensor(_arr(y).astype(np.float32).reshape(p.shape)))


_PERDA = {"mse": _al(F.mse_loss), "mean_squared_error": _al(F.mse_loss), "mae": _al(F.l1_loss), "huber": _al(F.huber_loss)}
_COM_LOGITS = {
    "sparse_categorical_crossentropy": (_sparse_logits, _sparse_prob),
    "categorical_crossentropy": (lambda y, p: F.cross_entropy(p, _arr(y).astype(np.float32)), _cat_prob),
    "binary_crossentropy": (_al(F.binary_cross_entropy_with_logits), _al(F.binary_cross_entropy)),
}
_OTIM = {"sgd": lambda p: optim.SGD(p, 0.01), "adam": optim.Adam, "adamw": optim.AdamW, "rmsprop": lambda p: optim.RMSprop(p, 1e-3)}


def _acuracia(y, p, logits):
    y, p = _arr(y), p
    if p.shape[-1] == 1:
        return float(((p > (0 if logits else 0.5)).reshape(-1) == (y.reshape(-1) > 0.5)).mean())
    y = y.argmax(-1) if y.shape == p.shape else y
    return float((p.argmax(-1).reshape(-1) == y.reshape(-1)).mean())


class History:
    def __init__(self): self.history, self.epoch = {}, []


class Callback:
    model = None
    def on_train_begin(self): pass
    def on_epoch_end(self, epoch, logs): pass
    def on_batch_end(self, batch, logs): pass


class callbacks:
    Callback = Callback

    class EarlyStopping(Callback):
        def __init__(self, monitor="val_loss", patience=3, min_delta=0.0, restore_best_weights=True):
            self.m, self.p, self.d, self.r = monitor, patience, min_delta, restore_best_weights

        def on_train_begin(self): self.melhor, self.ruim, self.pesos = None, 0, None

        def on_epoch_end(self, epoch, logs):
            if self.m not in logs:
                raise KeyError(f"EarlyStopping: '{self.m}' não existe; há {list(logs)}")
            v = -logs[self.m] if "acc" in self.m else logs[self.m]
            if self.melhor is None or v < self.melhor - self.d:
                self.melhor, self.ruim = v, 0
                self.pesos = {k: a.copy() for k, a in self.model.state_dict().items()} if self.r else None
            else:
                self.ruim += 1
                if self.ruim >= self.p:
                    self.model.stop_training = True
                    if self.pesos:
                        self.model.load_state_dict(self.pesos)

    class ModelCheckpoint(Callback):
        def __init__(self, arquivo, monitor="val_loss", save_best_only=True): self.a, self.m, self.s, self.melhor = arquivo, monitor, save_best_only, None

        def on_epoch_end(self, epoch, logs):
            v = logs.get(self.m)
            v = -v if v is not None and "acc" in self.m else v
            if not self.s or v is None or self.melhor is None or v < self.melhor:
                self.melhor = v
                self.model.save_weights(self.a)


class Model(nn.Module):
    """Herde e defina call(x), ou use Sequential."""
    def __init__(self):
        super().__init__()
        self.stop_training = False

    def call(self, x): raise NotImplementedError
    def forward(self, x): return self.call(x)

    def compile(self, optimizer="adam", loss="mse", metrics=(), from_logits=None, precision="float32", motor=None):
        """precision='int8' treina com multiplicações em int8 (IME/RVV).

        from_logits: None = descobre pela última ativação (softmax/sigmoid = probabilidades).
        """
        if isinstance(loss, str) and loss not in _PERDA and loss not in _COM_LOGITS:
            raise ValueError(f"perda desconhecida: {loss!r}. Existem: {list(_PERDA) + list(_COM_LOGITS)}")
        if isinstance(optimizer, str) and optimizer not in _OTIM:
            raise ValueError(f"otimizador desconhecido: {optimizer!r}. Existem: {list(_OTIM)}")
        self._cfg = dict(opt=optimizer, loss=loss, metrics=["accuracy" if m == "acc" else m for m in metrics], logits=from_logits, prec=(precision, motor))
        with precisao(precision, motor):
            pass
        self.optimizer = None if isinstance(optimizer, str) or callable(optimizer) else optimizer

    def _logits(self):
        if self._cfg["logits"] is not None:
            return self._cfg["logits"]
        ult = [m for m in self.modules() if getattr(m, "act", None)]
        filhos = list(self.children())
        return not (ult and filhos and ult[-1] is filhos[-1] and ult[-1].act in (F.softmax, F.sigmoid))

    def _perda(self, y, p):
        l = self._cfg["loss"]
        if callable(l):
            return l(y if isinstance(y, Tensor) else Tensor(y), p)
        return _PERDA[l](y, p) if l in _PERDA else _COM_LOGITS[l][0 if self._logits() else 1](y, p)

    def _exige(self):
        if not hasattr(self, "_cfg"):
            raise RuntimeError("chame compile() antes de treinar")

    def _montar(self, x):
        modo = self.training
        self.eval()
        with T.no_grad():
            self(Tensor(x[:1]))
        self.train(modo)

    def _registros(self, y, p, soma, n):
        for m in self._cfg["metrics"]:
            nome, v = ("accuracy", _acuracia(y, p, self._logits())) if m == "accuracy" else ("mae", float(np.abs(p - _arr(y).reshape(p.shape)).mean())) if m == "mae" else (m.__name__, float(m(y, p)))
            soma[nome] = soma.get(nome, 0) + v * n

    def fit(self, x, y, batch_size=32, epochs=1, validation_data=None, validation_split=0.0, shuffle=True, callbacks=(), verbose=1, clipnorm=None):
        self._exige()
        x, y = _arr(x), _arr(y)
        if len(x) != len(y):
            raise ValueError(f"x tem {len(x)} exemplos e y tem {len(y)}")
        if validation_split:
            c = int(len(x) * (1 - validation_split))
            validation_data, x, y = (x[c:], y[c:]), x[:c], y[:c]
        self._montar(x)
        if self.optimizer is None:
            o = self._cfg["opt"]
            self.optimizer = (_OTIM[o] if isinstance(o, str) else o)(list(self.parameters()))
        h, self.stop_training = History(), False
        for c in callbacks:
            c.model = self
            c.on_train_begin()
        lotes = -(-len(x) // batch_size)
        for ep in range(epochs):
            t0, soma, feitos = time.time(), {}, 0
            idx = T.gerador().permutation(len(x)) if shuffle else np.arange(len(x))
            self.train()
            for b in range(lotes):
                i = idx[b * batch_size:(b + 1) * batch_size]
                logs = self._passo(x[i], y[i], soma, clipnorm)
                feitos += len(i)
                for c in callbacks:
                    c.on_batch_end(b, logs)
                if verbose == 1 and sys.stdout.isatty() and (b % 10 == 0 or b == lotes - 1):
                    print(f"\r  {b + 1}/{lotes} - " + " - ".join(f"{k}: {v / feitos:.4f}" for k, v in soma.items()), end="", flush=True)
            logs = {k: v / feitos for k, v in soma.items()}
            if validation_data is not None:
                logs.update({"val_" + k: v for k, v in self.evaluate(*validation_data, batch_size=batch_size, verbose=0, return_dict=True).items()})
            h.epoch.append(ep)
            for k, v in logs.items():
                h.history.setdefault(k, []).append(v)
            if verbose:
                print(("\r" if sys.stdout.isatty() else "") + f"Época {ep + 1}/{epochs} - {time.time() - t0:.1f}s - " + " - ".join(f"{k}: {v:.4f}" for k, v in logs.items()))
            for c in callbacks:
                c.on_epoch_end(ep, logs)
            if self.stop_training:
                break
        self.eval()
        return h

    def _passo(self, xb, yb, soma, clipnorm=None):
        self.optimizer.zero_grad()
        with precisao(*self._cfg["prec"]):
            p = self(Tensor(xb))
            l = self._perda(yb, p)
            l.backward()
        if clipnorm:
            optim.clip_grad_norm_(self.optimizer.params, clipnorm)
        self.optimizer.step()
        v = l.item()
        soma["loss"] = soma.get("loss", 0) + v * len(xb)
        self._registros(yb, p.data, soma, len(xb))
        return {"loss": v}

    def evaluate(self, x, y, batch_size=128, verbose=1, return_dict=False):
        self._exige()
        x, y, soma, modo = _arr(x), _arr(y), {}, self.training
        self.eval()
        with T.no_grad(), precisao(*self._cfg["prec"]):
            for b in range(0, len(x), batch_size):
                p, yb = self(Tensor(x[b:b + batch_size])), y[b:b + batch_size]
                soma["loss"] = soma.get("loss", 0) + self._perda(yb, p).item() * len(yb)
                self._registros(yb, p.data, soma, len(yb))
        self.train(modo)
        r = {k: v / len(x) for k, v in soma.items()}
        if verbose:
            print(" - ".join(f"{k}: {v:.4f}" for k, v in r.items()))
        return r if return_dict else (list(r.values()) if len(r) > 1 else r["loss"])

    def predict(self, x, batch_size=128):
        x, modo = _arr(x), self.training
        self.eval()
        with T.no_grad():
            r = [self(Tensor(x[b:b + batch_size])).data for b in range(0, len(x), batch_size)]
        self.train(modo)
        return np.concatenate(r)

    def summary(self, input_shape=None):
        f = input_shape or next((m.input_shape for m in self.modules() if getattr(m, "input_shape", None)), None)
        if f:
            self._montar(np.zeros((1, *f), np.float32))
        print(f"{'Camada':<28}{'Parâmetros':>12}\n" + "-" * 40)
        for k, m in self.named_children():
            print(f"{k + ' ' + type(m).__name__:<28}{m.num_params():>12,}")
        print("-" * 40 + f"\n{'Total':<28}{self.num_params():>12,}")

    def save_weights(self, arquivo): arquivos.save(self, arquivo)
    def load_weights(self, arquivo): self.load_state_dict(arquivos.load(arquivo)); return self


class Sequential(Model):
    def __init__(self, camadas=()):
        super().__init__()
        self._n = 0
        for c in camadas:
            self.add(c)
        f = next((getattr(c, "input_shape", None) for c in camadas), None)
        if f:
            self._montar(np.zeros((1, *f), np.float32))

    def add(self, c): setattr(self, str(self._n), c); self._n += 1

    def call(self, x):
        for c in self.children():
            x = c(x)
        return x


class GradientTape:
    """with af.GradientTape() as fita: perda = ...  ;  fita.gradient(perda, variaveis)"""
    def __init__(self, persistent=False): self.p = persistent
    def __enter__(self): self._a = T.enable_grad(); self._a.__enter__(); return self
    def __exit__(self, *e): return self._a.__exit__(*e)
    def watch(self, t): t.requires_grad = True
    def gradient(self, alvo, fontes): return T.grad(alvo, fontes, retain_graph=self.p)


def Variable(v): return nn.Parameter(np.array(_arr(v)))


class optimizers:
    """Aceita a forma do Keras: optimizers.Adam(1e-3), sem passar parâmetros."""
    @staticmethod
    def Adam(learning_rate=1e-3, **k): return lambda p: optim.Adam(p, learning_rate, **k)
    @staticmethod
    def AdamW(learning_rate=1e-3, **k): return lambda p: optim.AdamW(p, learning_rate, **k)
    @staticmethod
    def SGD(learning_rate=0.01, momentum=0.0, **k): return lambda p: optim.SGD(p, learning_rate, momentum, **k)
    @staticmethod
    def RMSprop(learning_rate=1e-3): return lambda p: optim.RMSprop(p, learning_rate)

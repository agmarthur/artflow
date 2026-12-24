"""Coisas feitas para a placa: controle de temperatura, treino que sobrevive a queda de energia,
volta no tempo quando a perda explode e conta de memória antes de rodar."""
import glob, json, math, os, platform, threading, time
import numpy as np
from . import arquivos, nucleo as K, autograd as T
from .nucleo import L

_TERMO = glob.glob("/sys/class/thermal/thermal_zone*/temp")


def temperatura():
    """Temperatura mais alta da placa em °C (None se não houver sensor)."""
    t = []
    for z in _TERMO:
        try:
            with open(z) as f:
                t.append(int(f.read()) / 1000)
        except (OSError, ValueError):
            pass
    return max(t, default=None)


class _Vigia(threading.Thread):
    """Ajusta sozinho o ritmo do núcleo conforme a temperatura."""
    def __init__(self, maximo, uso):
        super().__init__(daemon=True, name="artflow-vigia")
        self.maximo, self.uso, self.parar = maximo, uso, threading.Event()
        self.ritmo, self.pior = uso, 0.0

    def ajustar(self, t):
        self.pior = max(self.pior, t)
        folga = self.maximo - t
        # 10 °C antes do limite começa a frear; no limite fica em 10%; 5 °C acima, no mínimo
        self.ritmo = self.uso if folga >= 10 else max(5, int(10 + (self.uso - 10) * folga / 10)) if folga > 0 else 10 if folga > -5 else 5
        L.af_set_duty(self.ritmo)

    def run(self):
        while not self.parar.wait(1.0):
            t = temperatura()
            if t is not None:
                self.ajustar(t)


_vigia = None


def protecao(temp_max=70, uso=100, nucleos=4):
    """Limita o esforço da placa.

    temp_max: °C. Perto dele o cálculo passa a fazer pausas; None desliga o controle.
    uso: % do tempo que o núcleo pode trabalhar (50 = metade do tempo descansando).
    nucleos: quantos dos 8 usar.
    """
    global _vigia
    if not 5 <= uso <= 100:
        raise ValueError("uso vai de 5 a 100")
    if _vigia:
        _vigia.parar.set()
        _vigia.join()
        _vigia = None
    K.usar_nucleos(nucleos)
    L.af_set_duty(int(uso))
    if temp_max is not None and temperatura() is not None:
        _vigia = _Vigia(temp_max, int(uso))
        _vigia.start()


def modo_noite():
    """O mais leve: 2 núcleos, metade do tempo parado, limite de 60 °C."""
    protecao(60, 50, 2)


def forca_total():
    """8 núcleos sem pausas; o freio de temperatura continua em 85 °C."""
    protecao(85, 100, 8)


def situacao():
    v = _vigia
    return {"temperatura": temperatura(), "temp_max": v and v.maximo, "pior_temperatura": v and v.pior, "ritmo_%": v.ritmo if v else None, "nucleos": K.nucleos()}


# ---------------------------------------------------------------- treino que não se perde
class TreinoSeguro:
    """Guarda tudo de tempos em tempos e continua do ponto exato depois de uma queda.

        seguro = af.TreinoSeguro("meu_treino", modelo, otimizador, a_cada=60)
        for passo, (x, y) in seguro.lotes(carregador, epocas=10):
            ...
            seguro.registrar(perda=perda.item())

    Rodar o mesmo script de novo continua de onde parou: pesos, otimizador, sorteios e posição
    nos dados. Um arquivo estragado é ignorado e o anterior é usado.
    """
    def __init__(self, pasta, modelo, otimizador=None, a_cada=60.0, manter=2):
        self.pasta, self.modelo, self.opt = os.fspath(pasta), modelo, otimizador
        self.a_cada, self.manter, self.passo, self.dados = a_cada, max(2, manter), 0, {}
        os.makedirs(self.pasta, exist_ok=True)
        self._ultimo = time.monotonic()
        self.retomado = self.restaurar()

    def _lista(self): return sorted(glob.glob(os.path.join(glob.escape(self.pasta), "passo-*.safetensors")))

    def salvar(self):
        d = {"m." + k: v for k, v in self.modelo.state_dict().items()}
        meta = {"passo": self.passo, "dados": json.dumps(self.dados), "rng": json.dumps(T._gerador.bit_generator.state), "semente": K.ler_semente()}
        if self.opt is not None:
            o = self.opt.state_dict()
            meta["opt"] = json.dumps({"t": o.pop("t"), "lr": o.pop("lr")})
            d.update({"o." + k: v for k, v in o.items()})
        arquivos.save(d, os.path.join(self.pasta, f"passo-{self.passo:010d}.safetensors"), meta)
        for velho in self._lista()[:-self.manter]:
            os.unlink(velho)
        self._ultimo = time.monotonic()

    def restaurar(self):
        for arq in reversed(self._lista()):
            try:
                d, meta = arquivos.load(arq, com_metadata=True)
            except OSError as e:
                print(f"[artflow] checkpoint ignorado: {e}")
                continue
            self.modelo.load_state_dict({k[2:]: v for k, v in d.items() if k.startswith("m.")})
            if self.opt is not None and "opt" in meta:
                self.opt.load_state_dict({**json.loads(meta["opt"]), **{k[2:]: v for k, v in d.items() if k.startswith("o.")}})
            T._gerador.bit_generator.state = json.loads(meta["rng"])
            K.fixar_semente(int(meta["semente"]))
            self.passo, self.dados = int(meta["passo"]), json.loads(meta["dados"])
            return True
        return False

    def registrar(self, **valores):
        """Guarda números (perda, acurácia...) junto do próximo checkpoint."""
        for k, v in valores.items():
            self.dados.setdefault(k, []).append([self.passo, float(v)])

    def lotes(self, loader, epocas=1):
        """Percorre os dados pulando o que já foi feito. O DataLoader precisa de `semente` se embaralhar."""
        if loader.shuffle and loader.semente is None:
            raise ValueError("para continuar do ponto exato, crie o DataLoader com semente=algum_número")
        por = len(loader)
        while self.passo < por * epocas:
            ep = self.passo // por
            idx = loader.indices(ep)
            for k in range(self.passo % por, por):
                yield self.passo, loader.lote(idx[k * loader.b:(k + 1) * loader.b])
                self.passo += 1
                if time.monotonic() - self._ultimo >= self.a_cada:
                    self.salvar()
        self.salvar()


class MaquinaDoTempo:
    """Guarda cópias na RAM e volta sozinha quando a perda explode ou vira NaN, com lr menor.

        tempo = af.MaquinaDoTempo(modelo, otimizador)
        perda.backward()
        if tempo.ok(perda): otimizador.step()     # False = acabou de voltar no tempo
    """
    def __init__(self, modelo, otimizador, a_cada=50, limite=4.0, corte_lr=0.5):
        self.m, self.o, self.n, self.lim, self.corte = modelo, otimizador, a_cada, limite, corte_lr
        self.media, self.i, self.voltas = None, 0, 0
        self._foto()

    def _foto(self):
        self.foto = ({k: v.copy() for k, v in self.m.state_dict().items()}, {k: np.copy(v) for k, v in self.o.state_dict().items()})

    def ok(self, perda):
        p = float(perda)
        if not math.isfinite(p) or (self.media is not None and self.i > 10 and p > self.lim * self.media + 1e-3):
            lr = self.o.lr * self.corte
            self.m.load_state_dict(self.foto[0])
            self.o.load_state_dict(self.foto[1])
            self.o.lr = lr
            self.o.zero_grad()
            self.voltas += 1
            self.i, self.media = 0, None
            return False
        self.media = p if self.media is None else 0.95 * self.media + 0.05 * p
        self.i += 1
        if self.i % self.n == 0 and p <= 1.5 * self.media:
            self._foto()
        return True


def memoria_livre():
    try:
        with open("/proc/meminfo") as f:
            return next(int(l.split()[1]) * 1024 for l in f if l.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return None


def vai_caber(modelo, exemplo, lote, otimizador="adam", verboso=True):
    """Estima a RAM do treino rodando a ida com 1 e 2 exemplos, antes de arriscar travar a placa.

    exemplo: um exemplo com o eixo do lote, ex.: af.randn(1, 784). Devolve um dicionário com 'cabe'.
    """
    ex = T._arr(exemplo)[:1]

    def ativacoes(n):
        r = modelo(T.Tensor(np.concatenate([ex] * n)))
        vistos, tot, pilha = set(), 0, [r]
        pesos = {id(p) for p in modelo.parameters()}
        while pilha:
            t = pilha.pop()
            if id(t) in vistos:
                continue
            vistos.add(id(t))
            if id(t) not in pesos:
                base = t.data if t.data.base is None else t.data.base
                if id(base) not in vistos:
                    vistos.add(id(base))
                    tot += t.data.nbytes
            pilha.extend(t._pais)
        return tot
    rng, sem = T._gerador.bit_generator.state, K.ler_semente()
    buf = {id(m): {k: b.data.copy() for k, b in m._buffers.items()} for m in modelo.modules()}
    a2, a3 = ativacoes(2), ativacoes(3)  # 2 e 3: BatchNorm não aceita lote de 1
    T._gerador.bit_generator.state = rng
    K.fixar_semente(sem)
    for m in modelo.modules():
        for k, v in buf[id(m)].items():
            m._buffers[k].data[...] = v
    por = a3 - a2
    pesos = sum(p.data.nbytes for p in modelo.parameters())
    copias = {"sgd": 1, "momentum": 2, "adam": 3}[otimizador]
    total = int((a2 - 2 * por) + 1.5 * por * lote + pesos * copias) + 16 * 2 ** 20
    livre = memoria_livre()
    maximo = max(0, int((livre * 0.8 - (total - 1.5 * por * lote)) / (1.5 * por))) if livre and por else None
    r = {"cabe": livre is None or total < livre * 0.8, "precisa_MB": round(total / 2 ** 20, 1), "livre_MB": livre and round(livre / 2 ** 20, 1), "lote_maximo": maximo}
    if verboso:
        print(f"treino com lote {lote}: ~{r['precisa_MB']} MB; livre: {r['livre_MB']} MB -> " + ("cabe" if r["cabe"] else f"NÃO cabe, use lote até {maximo}"))
    return r


if platform.machine() == "riscv64" and not os.environ.get("ARTFLOW_SEM_PROTECAO"):
    protecao()
else:
    K.usar_nucleos(min(4, os.cpu_count() or 1))

"""Ponte entre o Python e o núcleo em Rust (RVV, IME e multicore)."""
import ctypes, itertools, json, os, platform, threading, time
from contextlib import contextmanager
import numpy as np

_Z, _V, _I, _F, _U = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_uint32
_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_lib")
CACHE = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "artflow")


class Geo(ctypes.Structure):
    _fields_ = [(k, _Z) for k in "n c h w oc oh ow kh kw stride pad dil groups".split()]


def _isa():
    try:
        with open("/proc/cpuinfo") as f:
            for linha in f:
                if linha.startswith("isa"):
                    return linha.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def _tem_vetor(isa):
    base = isa.split("_")[0]
    return "v" in base[4:]


def _abrir():
    maq = platform.machine()
    if maq == "riscv64":
        nome = "libartflow-riscv64-rvv.so" if _tem_vetor(_isa()) and not os.environ.get("ARTFLOW_SEM_RVV") else "libartflow-riscv64.so"
    elif maq == "x86_64":
        nome = "libartflow-x86_64.so"
    else:
        raise ImportError(f"ArtFlow: não há núcleo compilado para '{maq}' (só riscv64 e x86_64)")
    lib = ctypes.CDLL(os.path.join(_PASTA, nome))
    lib.arquivo = nome
    for nome_f, res, args in [
        ("features", _U, []), ("set_threads", None, [_Z]), ("get_threads", _Z, []), ("set_ime", None, [_U]), ("set_duty", None, [_U]),
        ("busy_ns", ctypes.c_uint64, []), ("release", None, []), ("probe_ime", _I, [_Z]),
        ("matmul", None, [_Z, _Z, _Z, _Z, _V, _Z, _I, _V, _Z, _I, _V, _I, _U, _U]), ("igemm", None, [_Z, _Z, _Z, _V, _I, _V, _I, _V, _I]),
        ("quantize", _F, [_Z, _V, _V, _U]), ("unary", None, [_I, _Z, _V, _V, _F]), ("binary", None, [_I, _I, _Z, _Z, _V, _V, _V]),
        ("axpy", None, [_Z, _F, _V, _V]), ("sum", ctypes.c_double, [_Z, _V, _I]), ("softmax", None, [_Z, _Z, _V, _V, _I]),
        ("softmax_back", None, [_Z, _Z, _V, _V, _V]), ("norm", None, [_Z, _Z, _V, _V, _V, _F]), ("norm_back", None, [_Z, _Z, _V, _V, _V, _V]),
        ("scatter_add", None, [_Z, _Z, _V, _V, _V]), ("conv", None, [_V, _V, _V, _V, _I]), ("conv_back", None, [_V, _V, _V, _V, _V, _V, _I, _U]),
        ("maxpool", None, [_Z, _V, _V, _V, _V]), ("maxpool_back", None, [_Z, _Z, _Z, _V, _V, _V]),
        ("im2col_i8", None, [_V, _V, _V]), ("col2im_i32", None, [_V, _V, _V]),
        ("gather", None, [_Z, _V, _V, _V, _V]),
        ("sgd", None, [_Z, _V, _V, _V, _F, _F, _F, _I]), ("adam", None, [_Z, _V, _V, _V, _V] + [_F] * 8),
        ("int_requant", _I, [_Z, _V, _V, _U]), ("int_update", None, [_Z, _V, _V, _V, _I, _I, _I, _I]),
        ("int_softmax_ce", ctypes.c_int64, [_Z, _Z, _V, _I, _V, _V]),
    ]:
        f = getattr(lib, "af_" + nome_f)
        f.restype, f.argtypes = res, args
    return lib


L = _abrir()


def _medir_ime():
    """Descobre quais núcleos têm IME de verdade.

    Nos núcleos sem IME o kernel da placa move a thread escondido para um que tem; por isso
    conferimos em qual núcleo a instrução rodou. É feito em processos filhos: se der SIGILL,
    só o filho morre.
    """
    if not L.af_features() & 1 or "xsmtvdot" not in _isa() and "spacemit,x60" not in _uarch():
        return 0
    chave = platform.release() + "|" + _uarch() + "|" + str(sorted(os.sched_getaffinity(0)))
    arq = os.path.join(CACHE, "ime.json")
    try:
        with open(arq) as f:
            d = json.load(f)
        if d["chave"] == chave:
            return int(d["mascara"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    masc = 0
    for c in range(min(os.cpu_count() or 1, 8)):
        pid = os.fork()
        if pid == 0:
            r = 0
            try:
                r = L.af_probe_ime(c)
            finally:
                os._exit(r if r > 0 else 100)
        st = os.waitpid(pid, 0)[1]
        if os.WIFEXITED(st) and os.WEXITSTATUS(st) == c + 1:
            masc |= 1 << c
    try:
        os.makedirs(CACHE, exist_ok=True)
        with open(arq + ".tmp", "w") as f:
            json.dump({"chave": chave, "mascara": masc}, f)
        os.replace(arq + ".tmp", arq)
    except OSError:
        pass
    return masc


def _uarch():
    try:
        with open("/proc/cpuinfo") as f:
            for linha in f:
                if linha.startswith("uarch"):
                    return linha.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


IME_MASCARA = 0 if os.environ.get("ARTFLOW_SEM_IME") else _medir_ime()
L.af_set_ime(IME_MASCARA)

F32, IME, RVV, HETERO = -1, 0, 1, 2
MOTORES = {"ime": IME, "rvv": RVV, "ime+rvv": HETERO}


class _Estado(threading.local):
    motor = F32          # motor das multiplicações: F32 ou um dos int8
    int8_min = 20_000    # abaixo de tantas multiplicações (m·n·k), int8 não compensa
    grad = True


estado = _Estado()
padrao = {"int8": IME if IME_MASCARA else RVV}
_semente = itertools.count(1)


def semente_estocastica():
    return (next(_semente) * 2654435761 + 1) & 0xFFFFFFFF | 1


def fixar_semente(n):
    global _semente
    _semente = itertools.count(int(n))


def ler_semente():
    """Posição atual do contador (para checkpoints exatos)."""
    global _semente
    n = next(_semente)
    _semente = itertools.count(n)
    return n


@contextmanager
def precisao(tipo="int8", motor=None):
    """Escolhe como as multiplicações de matriz são calculadas dentro do `with`.

    precisao("int8")            int8 na IME (ou RVV, se não houver IME)
    precisao("int8", "rvv")     int8 só com RVV
    precisao("int8", "ime+rvv") os 8 núcleos na mesma conta: 0-3 com IME, 4-7 com RVV
    precisao("float32")         float32 com RVV

    Vale para a ida e para a volta (gradientes). Os pesos mestres continuam em float32;
    para treinar sem nenhum float, veja artflow.inteiro.
    """
    if tipo in ("int8", "i8"):
        novo = padrao["int8"] if motor is None else MOTORES[motor]
        if motor in ("ime", "ime+rvv") and not IME_MASCARA and platform.machine() == "riscv64":
            raise RuntimeError("este processador não tem IME; use motor='rvv'")
    elif tipo in ("float32", "float", "f32"):
        novo = F32
    else:
        raise ValueError(f"precisão desconhecida: {tipo!r} (use 'int8' ou 'float32')")
    antes, estado.motor = estado.motor, novo
    try:
        yield
    finally:
        estado.motor = antes


def usar_nucleos(n):
    """Quantos núcleos a biblioteca pode usar (1 a 8)."""
    if not 1 <= int(n) <= 8:
        raise ValueError("use de 1 a 8 núcleos")
    L.af_set_threads(int(n))


def nucleos():
    return L.af_get_threads()


def liberar_memoria():
    """Devolve ao sistema a memória de rascunho do núcleo."""
    L.af_release()


def info():
    f = L.af_features()
    return {"maquina": platform.machine(), "nucleo": L.arquivo, "rvv": bool(f & 1), "vlen": f >> 8,
            "nucleos_com_ime": [i for i in range(8) if IME_MASCARA >> i & 1], "nucleos_em_uso": nucleos()}


# ---------------------------------------------------------------- atalhos sobre numpy
def ptr(a):
    return a.__array_interface__["data"][0]


def f32(a):
    """Vetor float32 contíguo (sem copiar se já for)."""
    if a.size > 4096 and a.dtype == np.float32 and not a.flags.c_contiguous and all(s % 4 == 0 for s in a.strides):
        o, n = np.empty(a.shape, np.float32), a.ndim
        L.af_gather(n, (_Z * n)(*a.shape), (ctypes.c_ssize_t * n)(*(s // 4 for s in a.strides)), ptr(a), ptr(o))
        return o
    return np.ascontiguousarray(a, dtype=np.float32) if a.ndim else np.array(a, dtype=np.float32)


def unario(op, x, a=0.0):
    x = f32(x)
    o = np.empty_like(x)
    L.af_unary(op, x.size, ptr(x), ptr(o), a)
    return o


_OPS = {0: np.add, 1: np.subtract, 2: np.multiply, 3: np.divide, 6: lambda g, x: g * (x > 0)}
_INV = {0: 0, 1: 4, 2: 2, 3: 5}


def binario(op, a, b):
    if a.dtype == np.float32 and b.dtype == np.float32 and max(a.size, b.size) >= 64:
        if a.shape == b.shape:
            a, b = f32(a), f32(b)
            o = np.empty_like(a)
            L.af_binary(op, 0, a.size, 0, ptr(a), ptr(b), ptr(o))
            return o
        if b.size == 1 and b.ndim <= a.ndim:
            a, b = f32(a), f32(b)
            o = np.empty_like(a)
            L.af_binary(op, 1, a.size, 0, ptr(a), ptr(b), ptr(o))
            return o
        if a.size == 1 and a.ndim <= b.ndim and op in _INV:
            return binario_inv(op, b, a)
        if 0 < b.ndim < a.ndim and a.shape[a.ndim - b.ndim:] == b.shape and b.size >= 8:
            a, b = f32(a), f32(b)
            o = np.empty_like(a)
            L.af_binary(op, 2, a.size, b.size, ptr(a), ptr(b), ptr(o))
            return o
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return _OPS[op](a, b)


def binario_inv(op, b, a):
    a, b = f32(a), f32(b)
    o = np.empty_like(b)
    L.af_binary(_INV[op], 1, b.size, 0, ptr(b), ptr(a), ptr(o))
    return o


def somar_em(y, x, s=1.0):
    """y += s·x sem criar matriz nova."""
    if y.dtype == np.float32 and x.dtype == np.float32 and y.shape == x.shape and y.flags.c_contiguous and x.flags.c_contiguous:
        L.af_axpy(y.size, s, ptr(x), ptr(y))
    else:
        y += s * x
    return y


def mm(a, b, ta=False, tb=False, motor=F32, sa=0, sb=0):
    """a·b para matrizes 2D ou lotes 3D em float32. ta/tb transpõem sem copiar."""
    a, b = f32(a), f32(b)
    lote = a.shape[0] if a.ndim == 3 else 1
    (m, k) = a.shape[-2:][::-1] if ta else a.shape[-2:]
    (k2, n) = b.shape[-2:][::-1] if tb else b.shape[-2:]
    if k != k2:
        raise ValueError(f"matmul: tamanhos não combinam: ({m}×{k}) · ({k2}×{n})")
    c = np.zeros((lote, m, n) if a.ndim == 3 else (m, n), np.float32)
    if motor >= 0 and m * n * k < estado.int8_min:
        motor = F32
    if c.size and k:
        L.af_matmul(lote, m, n, k, ptr(a), m * k if a.ndim == 3 else 0, ta, ptr(b), n * k if b.ndim == 3 else 0, tb, ptr(c), motor, sa, sb)
    return c


def mm_int8(a, b, motor=None, ta=False, tb=False):
    """int8 · int8 -> int32 exato."""
    a, b = np.ascontiguousarray(a, np.int8), np.ascontiguousarray(b, np.int8)
    (m, k) = a.shape[::-1] if ta else a.shape
    (k2, n) = b.shape[::-1] if tb else b.shape
    if k != k2:
        raise ValueError(f"matmul int8: tamanhos não combinam: ({m}×{k}) · ({k2}×{n})")
    c = np.empty((m, n), np.int32)
    L.af_igemm(m, n, k, ptr(a), ta, ptr(b), tb, ptr(c), padrao["int8"] if motor is None else motor)
    return c


def afinar(verboso=True):
    """Mede esta placa por ~2 s e ajusta sozinho: melhor motor int8 e a partir de que tamanho int8 vale a pena."""
    rng = np.random.default_rng(0)

    def vel(n, motor):
        a = rng.standard_normal((n, n), np.float32)
        antes, estado.int8_min = estado.int8_min, 0
        try:
            mm(a, a, motor=motor)
            melhor = 1e9
            for _ in range(5):
                t = time.perf_counter()
                mm(a, a, motor=motor)
                melhor = min(melhor, time.perf_counter() - t)
        finally:
            estado.int8_min = antes
        return 2 * n ** 3 / melhor / 1e9

    motores = {"rvv": RVV, **({"ime": IME, "ime+rvv": HETERO} if IME_MASCARA else {})}
    tab = {"float32": {}, **{k: {} for k in motores}}
    for n in (16, 32, 64, 128, 256, 384):
        tab["float32"][n] = vel(n, F32)
        for k, m in motores.items():
            tab[k][n] = vel(n, m)
    melhor = max(motores, key=lambda k: tab[k][256] + tab[k][384])
    padrao["int8"] = motores[melhor]
    minimo = next((n for n in (16, 32, 64, 128, 256, 384) if tab[melhor][n] > tab["float32"][n]), 512)
    estado.int8_min = _Estado.int8_min = minimo ** 3
    if verboso:
        print("Gop/s  " + "".join(f"{n:>8}" for n in tab["float32"]))
        for k, v in tab.items():
            print(f"{k:8s}" + "".join(f"{x:8.1f}" for x in v.values()))
        print(f"int8 vai usar '{melhor}', a partir de matrizes ~{minimo}×{minimo}")
    return tab

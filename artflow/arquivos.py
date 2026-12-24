"""Salvar e abrir modelos no formato .safetensors (o mesmo aceito pelo PyTorch/Hugging Face).

A gravação é à prova de queda de energia: escreve num arquivo temporário, força a ida ao disco
(fsync) e só então troca de nome. Ou fica o arquivo antigo inteiro, ou o novo inteiro.
"""
import json, os, struct, zlib
import numpy as np
from .autograd import Tensor

_TIPO = {"F32": "<f4", "F64": "<f8", "F16": "<f2", "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "|i1", "U8": "|u1", "BOOL": "|b1"}
_NOME = {np.dtype(v): k for k, v in _TIPO.items()}


def save(dados, arquivo, metadata=None):
    """dados: um módulo, ou dicionário nome -> tensor/numpy."""
    d = dados.state_dict() if hasattr(dados, "state_dict") else dados
    cab, partes, pos, crc = {}, [], 0, 0
    for k, v in d.items():
        a = np.ascontiguousarray(v.data if isinstance(v, Tensor) else v)
        a = a.reshape(np.shape(v))
        if a.dtype not in _NOME:
            raise TypeError(f"{k}: tipo {a.dtype} não pode ser salvo")
        cab[k] = {"dtype": _NOME[a.dtype], "shape": list(a.shape), "data_offsets": [pos, pos + a.nbytes]}
        b = a.tobytes()
        crc = zlib.crc32(b, crc)
        partes.append(b)
        pos += a.nbytes
    cab["__metadata__"] = {**{str(k): str(v) for k, v in (metadata or {}).items()}, "artflow_crc32": str(crc)}
    h = json.dumps(cab).encode()
    h += b" " * (-len(h) % 8)
    arquivo = os.path.abspath(os.fspath(arquivo))
    tmp = f"{arquivo}.tmp{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h)
            for b in partes:
                f.write(b)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, arquivo)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    dfd = os.open(os.path.dirname(arquivo), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def load(arquivo, com_metadata=False):
    """Abre um .safetensors. Se foi salvo pelo ArtFlow, confere se o conteúdo não estragou."""
    with open(arquivo, "rb") as f:
        b = f.read()
    try:
        n = struct.unpack("<Q", b[:8])[0]
        cab = json.loads(b[8:8 + n])
    except (struct.error, ValueError) as e:
        raise OSError(f"{arquivo}: não é um .safetensors válido") from e
    meta = cab.pop("__metadata__", {})
    corpo = memoryview(b)[8 + n:]
    if any(v["data_offsets"][1] > len(corpo) for v in cab.values()):
        raise OSError(f"{arquivo}: arquivo cortado")
    if "artflow_crc32" in meta and zlib.crc32(corpo) != int(meta["artflow_crc32"]):
        raise OSError(f"{arquivo}: conteúdo corrompido (CRC não confere)")
    r = {}
    for k, v in cab.items():
        if v["dtype"] == "BF16":
            u = np.frombuffer(corpo[slice(*v["data_offsets"])], "<u2").astype(np.uint32) << 16
            r[k] = u.view(np.float32).reshape(v["shape"])
        else:
            r[k] = np.frombuffer(corpo[slice(*v["data_offsets"])], _TIPO[v["dtype"]]).reshape(v["shape"]).copy()
    return (r, meta) if com_metadata else r

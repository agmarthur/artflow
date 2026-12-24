"""Conjuntos de dados e lotes."""
import numpy as np
from .autograd import Tensor, _arr
from . import autograd as T


class Dataset:
    def __len__(self): raise NotImplementedError
    def __getitem__(self, i): raise NotImplementedError


class TensorDataset(Dataset):
    def __init__(self, *ts):
        self.ts = [_arr(t) for t in ts]
        if len({len(t) for t in self.ts}) != 1:
            raise ValueError("todos os tensores precisam ter a mesma quantidade de exemplos")

    def __len__(self): return len(self.ts[0])
    def __getitem__(self, i): return tuple(t[i] for t in self.ts)


class DataLoader:
    """Entrega lotes. Com `semente`, a ordem de cada época é sempre a mesma (use com TreinoSeguro)."""
    def __init__(self, dataset, batch_size=32, shuffle=False, drop_last=False, semente=None):
        self.ds, self.b, self.shuffle, self.drop, self.semente = dataset, batch_size, shuffle, drop_last, semente

    def __len__(self): return len(self.ds) // self.b if self.drop else -(-len(self.ds) // self.b)

    def indices(self, epoca=0):
        n = len(self.ds)
        if not self.shuffle:
            return np.arange(n)
        g = T.gerador() if self.semente is None else np.random.default_rng((self.semente, epoca))
        return g.permutation(n)

    def lote(self, idx):
        if isinstance(self.ds, TensorDataset):
            return tuple(Tensor(x) for x in self.ds[idx])
        itens = [self.ds[int(i)] for i in idx]
        if isinstance(itens[0], (tuple, list)):
            return tuple(Tensor(np.stack([_arr(x) for x in c])) for c in zip(*itens))
        return Tensor(np.stack([_arr(x) for x in itens]))

    def __iter__(self):
        i = self.indices()
        for k in range(len(self)):
            yield self.lote(i[k * self.b:(k + 1) * self.b])


def random_split(ds, partes, semente=0):
    i, r, p = np.random.default_rng(semente).permutation(len(ds)), [], 0
    for n in partes:
        r.append(Subset(ds, i[p:p + n]))
        p += n
    return r


class Subset(Dataset):
    def __init__(self, ds, idx): self.ds, self.idx = ds, idx
    def __len__(self): return len(self.idx)
    def __getitem__(self, i): return self.ds[self.idx[i]]


def mnist(pasta=None, treino=None, teste=None):
    """Lê o MNIST (arquivos *-ubyte.gz já baixados). Devolve (x, y, x_teste, y_teste); x em uint8 (N, 28, 28)."""
    import gzip, os
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pastas = [pasta] if pasta else [os.environ.get("ARTFLOW_MNIST", ""), os.path.join(raiz, "data"), "data", "~/mnist"]
    p = next((os.path.expanduser(q) for q in pastas if q and os.path.exists(os.path.join(os.path.expanduser(q), "train-images-idx3-ubyte.gz"))), None)
    if p is None:
        raise FileNotFoundError("MNIST não encontrado: coloque train-images-idx3-ubyte.gz e os outros 3 arquivos na pasta 'data' do ArtFlow, ou passe a pasta.")

    def ler(nome, cab, n, forma):
        tam = int(np.prod(forma, dtype=np.int64))
        with gzip.open(os.path.join(p, nome)) as f:
            b = f.read() if n is None else f.read(cab + n * tam)
        return np.frombuffer(b, np.uint8, offset=cab).reshape((-1,) + forma)
    return (ler("train-images-idx3-ubyte.gz", 16, treino, (28, 28)), ler("train-labels-idx1-ubyte.gz", 8, treino, ()).astype(np.int64),
            ler("t10k-images-idx3-ubyte.gz", 16, teste, (28, 28)), ler("t10k-labels-idx1-ubyte.gz", 8, teste, ()).astype(np.int64))

"""ArtFlow: treino de redes neurais para a Orange Pi RV2 (SpacemiT K1), com RVV e IME.

Estilo PyTorch:   af.Tensor, af.nn, af.optim, af.data
Estilo Keras:     af.keras
Só aqui:          af.inteiro, af.protecao, af.TreinoSeguro, af.MaquinaDoTempo, af.crescer, af.podar, af.vai_caber, af.afinar
"""
from .autograd import *  # noqa: F401,F403
from .autograd import Tensor, no_grad, enable_grad, grad, manual_seed  # noqa: F401
from .nucleo import precisao, usar_nucleos, nucleos, info, afinar, liberar_memoria, mm_int8  # noqa: F401
from . import functional, nn, optim, data, arquivos, placa, evolucao, inteiro, keras  # noqa: F401
from .arquivos import save, load  # noqa: F401
from .placa import protecao, modo_noite, forca_total, situacao, temperatura, TreinoSeguro, MaquinaDoTempo, vai_caber  # noqa: F401
from .evolucao import crescer, podar  # noqa: F401
from .keras import GradientTape, Variable  # noqa: F401

float32, float64, int8, int32, int64 = "float32", "float64", "int8", "int32", "int64"
__version__ = "0.1.0"

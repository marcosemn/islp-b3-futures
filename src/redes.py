"""Redes neurais do cap. 10 (PyTorch, CPU): janelas de séries para os modelos de sequência,
redes densas e recorrentes (RNN simples e LSTM) e o laço de treino com minilotes.

As entradas de um modelo são uma lista de arrays com as mesmas linhas (por exemplo, [janelas, horário]);
cada lote sorteado pega as mesmas linhas de todos eles."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn


def janelas(Z: np.ndarray, segmentos: np.ndarray, L: int) -> np.ndarray:
    """Para cada linha t, as linhas t − L + 1, ..., t do mesmo trecho de negociação, em ordem no tempo:
    um array n × L × (k + 1), com as k séries de Z e, na última coluna, 1 se a posição existe e 0 se cai
    antes do começo do trecho. Nas posições que não existem, as séries valem 0 (a média, se Z estiver
    padronizada). Supõe as linhas em ordem no tempo e cada trecho contíguo."""
    Z = np.asarray(Z, dtype=np.float32)
    seg = np.asarray(segmentos)
    n, k = Z.shape
    novo = np.r_[True, seg[1:] != seg[:-1]]
    inicio = np.maximum.accumulate(np.where(novo, np.arange(n), 0))
    pos = np.arange(n) - inicio                                   # posição da linha dentro do trecho
    out = np.zeros((n, L, k + 1), np.float32)
    for lag in range(L):
        ok = pos >= lag
        out[ok, L - 1 - lag, :k] = Z[np.flatnonzero(ok) - lag]
        out[ok, L - 1 - lag, k] = 1.0
    return out


class Densa(nn.Module):
    """Rede densa (feed-forward): camadas ocultas com ReLU, cada uma seguida de dropout, e uma unidade
    de saída linear. Recebe uma ou mais matrizes, que são concatenadas (janelas são achatadas)."""

    def __init__(self, p: int, camadas: Sequence[int] = (50,), dropout: Sequence[float] = (0.4,)):
        super().__init__()
        partes, entrada = [], p
        for k, phi in zip(camadas, dropout):
            partes += [nn.Linear(entrada, k), nn.ReLU(), nn.Dropout(phi)]
            entrada = k
        partes.append(nn.Linear(entrada, 1))
        self.rede = nn.Sequential(*partes)

    def forward(self, *x):
        x = torch.cat([xi.flatten(1) for xi in x], dim=1)
        return self.rede(x).squeeze(-1)


class Recorrente(nn.Module):
    """RNN simples (tanh) ou LSTM com K unidades, que lê a janela do começo ao fim. O estado no fim da
    janela passa por dropout e, junto com as features extras (o horário do minuto t), por uma camada
    linear de saída, como na RNN do lab do livro (NYSE)."""

    def __init__(self, tipo: str, k: int, K: int = 12, p_extra: int = 0, dropout: float = 0.1):
        super().__init__()
        classe = {"rnn": nn.RNN, "lstm": nn.LSTM}[tipo]
        self.rec = classe(k, K, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.saida = nn.Linear(K + p_extra, 1)

    def forward(self, x, extra=None):
        a, _ = self.rec(x)
        h = self.drop(a[:, -1])
        if extra is not None:
            h = torch.cat([h, extra], dim=1)
        return self.saida(h).squeeze(-1)


def n_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters())


def prever(modelo: nn.Module, entradas: Sequence[np.ndarray], lote: int = 4096, prob: bool = False) -> np.ndarray:
    """Previsões no modo de avaliação (sem dropout), em lotes. Com prob=True, aplica a sigmoide
    (classificação com perda logística)."""
    modelo.eval()
    n = len(entradas[0])
    with torch.no_grad():
        saida = np.concatenate([modelo(*[torch.from_numpy(np.array(a[i:i + lote], dtype=np.float32)) for a in entradas]).numpy()
                                for i in range(0, n, lote)])
    return 1 / (1 + np.exp(-saida)) if prob else saida


def treinar(fabrica: Callable[[], nn.Module], entradas: Sequence[np.ndarray], y: np.ndarray, epocas: int,
            lote: int = 512, lr: float = 3e-3, semente: int = 0, perda: str = "mse", decaimento: float = 0.0,
            avaliar: Callable[[nn.Module], object] | None = None):
    """Ajusta o modelo de `fabrica()` com Adam e minilotes sorteados a cada época.

    A semente fixa os pesos iniciais, o sorteio dos lotes e o dropout. `perda` é "mse" (regressão) ou
    "logistica" (classificação binária, saída em log da chance). `decaimento` é a penalidade ridge nos
    pesos (o `weight_decay` do Adam do PyTorch, que soma decaimento × θ ao gradiente). Se `avaliar` for
    dado, é chamado no fim de cada época, no modo de avaliação. Devolve (modelo, lista das avaliações)."""
    torch.manual_seed(semente)
    modelo = fabrica()
    opt = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=decaimento)
    f_perda = nn.MSELoss() if perda == "mse" else nn.BCEWithLogitsLoss()
    tens = [torch.from_numpy(np.array(a, dtype=np.float32)) for a in entradas]          # cópia: os arrays dos processos paralelos chegam só para leitura
    alvo = torch.from_numpy(np.asarray(y, dtype=np.float32))
    gerador = torch.Generator().manual_seed(semente)
    n = len(alvo)
    historico = []
    for _ in range(epocas):
        modelo.train()
        ordem = torch.randperm(n, generator=gerador)
        for i in range(0, n, lote):
            b = ordem[i:i + lote]
            opt.zero_grad()
            f_perda(modelo(*[t[b] for t in tens]), alvo[b]).backward()
            opt.step()
        if avaliar is not None:
            modelo.eval()
            historico.append(avaliar(modelo))
    modelo.eval()
    return modelo, historico

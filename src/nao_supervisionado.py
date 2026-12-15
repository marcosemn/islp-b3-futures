"""Aprendizado não supervisionado nas barras de 1 minuto (cap. 12).

`matriz_dias` monta a matriz pregões × janelas do dia, com o log da volatilidade realizada de cada
janela: cada pregão vira uma observação, e a curva de agitação do dia, as variáveis.
`preencher_matriz` é o algoritmo 12.1 do livro: preenche as entradas que faltam com a aproximação de
posto M da própria matriz, refazendo a PCA até o erro nas entradas observadas parar de cair.
`ari_permutacoes` calcula de uma vez o índice de Rand ajustado de uma partição contra muitas permutações
de outra, para o teste de permutação."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import trading_segments


def matriz_dias(barras: pd.DataFrame, largura: int = 30, inicio: str = "09:00", fim: str = "18:30",
                atraso_min=None, paridade: int | None = None) -> pd.DataFrame:
    """Uma linha por pregão e uma coluna por janela de `largura` minutos, de `inicio` a `fim`, com o log
    da volatilidade realizada da janela: 0,5·log da média dos log-retornos de 1 minuto ao quadrado, em
    bps (o log da volatilidade por minuto).

    O retorno da primeira barra de cada trecho de negociação, que atravessa a noite ou uma pausa, não
    entra. Uma janela em que o preço não se mexe em nenhum minuto (mercado parado num leilão ou no
    limite de oscilação) ou sem nenhum retorno fica vazia (NaN): ali não houve formação de preço.

    `atraso_min` troca o relógio: um número de minutos, ou um por pregão (indexado pela data), a
    subtrair do horário de Brasília antes de cortar as janelas; com o atraso de Nova York (60 ou 120
    minutos, conforme o horário de verão dos EUA), as janelas ficam no relógio de lá.

    `paridade` (0 ou 1) usa só os retornos das barras de minuto par ou ímpar: as duas metades medem a
    mesma janela de forma independente, para a confiabilidade por metades."""
    t = barras.index
    seg = trading_segments(t)
    r = np.diff(1e4 * np.log(barras["close"].to_numpy(float)), prepend=np.nan)
    r[np.r_[True, seg[1:] != seg[:-1]]] = np.nan
    if paridade is not None:
        r[np.asarray(t.minute) % 2 != paridade] = np.nan
    dia = t.normalize()
    minuto = np.asarray(t.hour * 60 + t.minute, float)
    if atraso_min is not None:
        atraso = pd.Series(atraso_min, index=dia.unique()) if np.isscalar(atraso_min) else pd.Series(atraso_min)
        minuto -= atraso.reindex(dia).to_numpy(float)
    h0, h1 = (int(h) * 60 + int(m) for h, m in (s.split(":") for s in (inicio, fim)))
    dentro = (minuto >= h0) & (minuto < h1)
    janela = ((minuto - h0) // largura).astype(int)
    df = pd.DataFrame({"dia": dia, "janela": janela, "r2": r**2, "mexeu": np.where(np.isnan(r), np.nan, r != 0)})[dentro]
    g = df.groupby(["dia", "janela"])
    rv = g["r2"].mean().unstack()
    mexeu = g["mexeu"].max().unstack()
    n_jan = (h1 - h0 + largura - 1) // largura
    L = (0.5 * np.log(rv.where(mexeu > 0))).reindex(columns=range(n_jan))
    L.columns = [f"{(h0 + k * largura) // 60:02d}:{(h0 + k * largura) % 60:02d}" for k in range(n_jan)]
    L.index.name, L.columns.name = "dia", "janela"
    return L


def preencher_matriz(X, M: int, tol: float = 1e-7, max_iter: int = 1000):
    """Algoritmo 12.1 do livro, com as colunas centradas: (1) preenche cada entrada faltante (NaN) com
    a média observada da coluna; (2) repete: (a) aproxima a matriz preenchida pelas médias das colunas
    mais as M primeiras componentes principais (a SVD da matriz centrada); (b) troca só as entradas
    faltantes por essa aproximação; (c) mede o erro quadrático médio da aproximação nas entradas
    observadas, até a queda relativa ficar abaixo de `tol`. As entradas observadas nunca mudam.

    Com M = 0, devolve a matriz preenchida com as médias das colunas. Devolve a matriz preenchida e o
    número de voltas."""
    X = np.asarray(X, float)
    falta = np.isnan(X)
    Xh = np.where(falta, np.nanmean(X, axis=0), X)
    if M == 0 or not falta.any():
        return Xh, 0
    obs = ~falta
    mss0 = np.mean((X[obs] - np.broadcast_to(Xh.mean(0), X.shape)[obs]) ** 2)
    anterior = np.inf
    for volta in range(1, max_iter + 1):
        mu = Xh.mean(0)
        U, s, Vt = np.linalg.svd(Xh - mu, full_matrices=False)
        A = mu + (U[:, :M] * s[:M]) @ Vt[:M]
        Xh[falta] = A[falta]
        mss = np.mean((X[obs] - A[obs]) ** 2)
        if (anterior - mss) / mss0 < tol:
            break
        anterior = mss
    return Xh, volta


def ari_permutacoes(a, b, perms) -> np.ndarray:
    """Índice de Rand ajustado (ARI) entre `a` permutado por cada linha de `perms` e `b`: o mesmo que
    `adjusted_rand_score(a[p], b)` para cada linha p, sem laço. Permutar não muda os tamanhos dos grupos
    de cada partição, então só a soma dos pares concordantes da tabela de contingência muda."""
    a, b, perms = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1], np.asarray(perms)
    A, B = np.eye(a.max() + 1)[a], np.eye(b.max() + 1)[b]
    tab = np.einsum("pik,ij->pkj", A[perms], B)

    def pares(x):
        return x * (x - 1) / 2

    sa, sb = pares(A.sum(0)).sum(), pares(B.sum(0)).sum()
    esperado, maximo = sa * sb / pares(len(a)), (sa + sb) / 2
    return (pares(tab).sum((1, 2)) - esperado) / (maximo - esperado)

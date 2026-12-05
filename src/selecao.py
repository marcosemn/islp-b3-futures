"""Seleção de subconjuntos, regularização e redução de dimensão (ISLP, cap. 6).

As funções recebem X (n × p) e y já separados em ajuste e validação pelo chamador. Internamente,
X é padronizado com a média e o desvio-padrão do próprio pedaço de ajuste e y é centrado, o que
equivale a ajustar um intercepto sem penalizá-lo. Os coeficientes devolvidos ficam na escala
padronizada; `prever` cuida da volta para a escala original.

Mínimos quadrados em muitos subconjuntos usam a matriz de Gram X'X, somada uma vez: o RSS de um
subconjunto S é y'y − c_S' (X_S'X_S)⁻¹ c_S, com c = X'y.
"""

from __future__ import annotations

import itertools

import numpy as np


class Padronizacao:
    """Média e desvio-padrão de cada coluna de X e média de y, estimados no pedaço de ajuste."""

    def __init__(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.media = X.mean(0)
        self.dp = X.std(0)
        self.dp[self.dp == 0] = 1.0          # coluna constante no ajuste: fica zerada, sem dividir por 0
        self.y_media = None if y is None else float(np.mean(y))

    def x(self, X):
        return (np.asarray(X, dtype=float) - self.media) / self.dp

    def y(self, y):
        return np.asarray(y, dtype=float) - self.y_media


def prever(pad: Padronizacao, coefs, Xnovo):
    """Previsões na escala original. `coefs` é (p,) ou (p, m), na escala padronizada."""
    return pad.x(Xnovo) @ np.asarray(coefs) + pad.y_media


# ---------------------------------------------------------------- mínimos quadrados em subconjuntos

def _gram(X, y):
    pad = Padronizacao(X, y)
    Xs, yc = pad.x(X), pad.y(y)
    return pad, Xs.T @ Xs, Xs.T @ yc, float(yc @ yc)


def _ols_sub(G, c, cols):
    cols = list(cols)
    if not cols:
        return np.zeros(0)
    return np.linalg.lstsq(G[np.ix_(cols, cols)], c[cols], rcond=None)[0]


def _rss_sub(G, c, tss, cols):
    b = _ols_sub(G, c, cols)
    return tss - float(c[list(cols)] @ b) if len(b) else tss


def coefs_subconjunto(X, y, cols):
    """Ajuste de mínimos quadrados com as colunas `cols`; devolve (padronização, coeficientes com p posições)."""
    pad, G, c, _ = _gram(X, y)
    b = np.zeros(G.shape[0])
    b[list(cols)] = _ols_sub(G, c, cols)
    return pad, b


def melhor_subconjunto(X, y, max_k=None, todos=False):
    """Seleção do melhor subconjunto (6.1.1): para cada tamanho k, o subconjunto de menor RSS entre
    todos os C(p, k). Devolve (conjuntos, rss), com conjuntos[k] e rss[k] para k = 0..max_k; com
    todos=True, também a lista dos RSS de todos os subconjuntos de cada tamanho."""
    _, G, c, tss = _gram(X, y)
    p = G.shape[0]
    max_k = p if max_k is None else max_k
    conjuntos, rss, rss_todos = [()], [tss], [np.array([tss])]
    for k in range(1, max_k + 1):
        subs = list(itertools.combinations(range(p), k))
        valores = np.array([_rss_sub(G, c, tss, s) for s in subs])
        i = int(np.argmin(valores))
        conjuntos.append(subs[i])
        rss.append(valores[i])
        rss_todos.append(valores)
    if todos:
        return conjuntos, np.array(rss), rss_todos
    return conjuntos, np.array(rss)


def stepwise_frente(X, y, max_k=None):
    """Seleção para a frente (6.1.2): começa sem features e, a cada passo, acrescenta a que mais reduz
    o RSS. Devolve (ordem de entrada, rss[k] do modelo com as k primeiras)."""
    _, G, c, tss = _gram(X, y)
    p = G.shape[0]
    max_k = p if max_k is None else max_k
    ordem, rss, resto = [], [tss], list(range(p))
    while resto and len(ordem) < max_k:
        j = min(resto, key=lambda j: _rss_sub(G, c, tss, ordem + [j]))
        ordem.append(j)
        resto.remove(j)
        rss.append(_rss_sub(G, c, tss, ordem))
    return ordem, np.array(rss)


def stepwise_tras(X, y):
    """Seleção para trás (6.1.2): começa com todas as features e, a cada passo, tira a que menos aumenta
    o RSS. Devolve (conjuntos, rss), com conjuntos[k] e rss[k] para k = 0..p."""
    _, G, c, tss = _gram(X, y)
    atual = list(range(G.shape[0]))
    conjuntos, rss = {len(atual): tuple(atual)}, {len(atual): _rss_sub(G, c, tss, atual)}
    while atual:
        j = min(atual, key=lambda j: _rss_sub(G, c, tss, [i for i in atual if i != j]))
        atual = [i for i in atual if i != j]
        conjuntos[len(atual)] = tuple(atual)
        rss[len(atual)] = _rss_sub(G, c, tss, atual)
    ks = sorted(conjuntos)
    return [conjuntos[k] for k in ks], np.array([rss[k] for k in ks])


def criterios(rss, n: int, sigma2: float, tss: float):
    """Cp, AIC, BIC e R² ajustado (ISLP, eq. 6.2 a 6.4) para modelos com d = 0, 1, ... features.
    `sigma2` é a variância do erro estimada no modelo com todas as features."""
    rss = np.asarray(rss, dtype=float)
    d = np.arange(len(rss))
    return {"Cp": (rss + 2 * d * sigma2) / n,
            "AIC": (rss + 2 * d * sigma2) / (n * sigma2),
            "BIC": (rss + np.log(n) * d * sigma2) / n,
            "R² ajustado": 1 - (rss / (n - d - 1)) / (tss / (n - 1))}


# ---------------------------------------------------------------- regularização e redução de dimensão

def ridge_caminho(X, y, lambdas):
    """Ridge (6.2.1) para vários λ de uma vez, pela decomposição SVD de X padronizado. Minimiza
    (1/n)·‖y − Xβ‖² + λ‖β‖², com λ por observação, para que o mesmo λ valha em pedaços de tamanhos
    diferentes. Devolve (padronização, coeficientes p × len(lambdas))."""
    pad = Padronizacao(X, y)
    U, s, Vt = np.linalg.svd(pad.x(X), full_matrices=False)
    n = len(y)
    uy = U.T @ pad.y(y)
    fator = s[:, None] / (s[:, None] ** 2 + n * np.asarray(lambdas)[None, :])
    return pad, Vt.T @ (fator * uy[:, None])


def pcr(X, y, max_m=None):
    """Regressão em componentes principais (6.3.1): mínimos quadrados em y nas M primeiras componentes de
    X padronizado, para M = 1..max_m. Devolve (padronização, coeficientes p × max_m, variância explicada)."""
    pad = Padronizacao(X, y)
    U, s, Vt = np.linalg.svd(pad.x(X), full_matrices=False)
    max_m = len(s) if max_m is None else max_m
    contrib = Vt.T[:, :max_m] * ((U[:, :max_m].T @ pad.y(y)) / s[:max_m])[None, :]
    return pad, np.cumsum(contrib, axis=1), s ** 2 / np.sum(s ** 2)


def pls(X, y, max_m: int):
    """Mínimos quadrados parciais com uma resposta (PLS1, 6.3.2), pelo algoritmo NIPALS, em X padronizado.
    Cada direção é a combinação das features mais correlacionada com o que ainda sobra de y.
    Devolve (padronização, coeficientes p × max_m)."""
    pad = Padronizacao(X, y)
    Xr, yr = pad.x(X).copy(), pad.y(y).copy()
    W, P, q = [], [], []
    for _ in range(max_m):
        w = Xr.T @ yr
        w /= np.linalg.norm(w)
        t = Xr @ w
        tt = t @ t
        p_, q_ = Xr.T @ t / tt, yr @ t / tt
        Xr -= np.outer(t, p_)
        yr -= q_ * t
        W.append(w), P.append(p_), q.append(q_)
    W, P, q = np.array(W).T, np.array(P).T, np.array(q)
    coefs = [W[:, :m] @ np.linalg.solve(P[:, :m].T @ W[:, :m], q[:m]) for m in range(1, max_m + 1)]
    return pad, np.array(coefs).T

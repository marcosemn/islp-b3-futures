"""Esquemas de validação cruzada e R² fora da amostra usados a partir do cap. 5.

Cada esquema devolve uma lista de pares (posições de ajuste, posições de validação), com as posições
relativas ao conjunto de treino. `dias` é o pregão de cada linha (index.normalize())."""

from __future__ import annotations

import numpy as np


def r2(y, prev, ref) -> float:
    """R² fora da amostra (%), como no cap. 2: 1 − erro quadrático do modelo / erro de prever `ref`
    (a média do pedaço de ajuste)."""
    y = np.asarray(y)
    return 100 * (1 - np.sum((y - prev) ** 2) / np.sum((y - ref) ** 2))


def folds_minutos(n: int, k: int, semente: int):
    """k-fold comum (o do livro): minutos sorteados, sem olhar a ordem no tempo."""
    perm = np.random.default_rng(semente).permutation(n)
    vals = [np.sort(perm[i::k]) for i in range(k)]
    return [(np.setdiff1d(np.arange(n), v), v) for v in vals]


def folds_pregoes(dias, k: int, embargo: int = 0):
    """k-fold por blocos: pregões consecutivos no mesmo fold. `embargo` tira do ajuste os pregões
    logo depois do bloco de validação."""
    dias = np.asarray(dias)
    unicos = np.array(sorted(np.unique(dias)))
    out = []
    for g in np.array_split(np.arange(len(unicos)), k):
        val = np.isin(dias, unicos[g])
        fora = unicos[g[-1] + 1: g[-1] + 1 + embargo]
        fit = ~val & ~np.isin(dias, fora)
        out.append((np.flatnonzero(fit), np.flatnonzero(val)))
    return out


def folds_walk_forward(dias, primeiro: int):
    """Ajusta com todos os pregões anteriores e valida no seguinte (janela expansiva), a partir do
    pregão de posição `primeiro` (0 = o primeiro pregão)."""
    dias = np.asarray(dias)
    unicos = np.array(sorted(np.unique(dias)))
    return [(np.flatnonzero(dias < unicos[i]), np.flatnonzero(dias == unicos[i])) for i in range(primeiro, len(unicos))]


def _r2_fold(prever_grade, X, y, fit, val):
    P = np.asarray(prever_grade(X[fit], y[fit], X[val]))
    P = P[:, None] if P.ndim == 1 else P
    base = np.mean((y[val] - y[fit].mean()) ** 2)
    return 100 * (1 - np.mean((y[val][:, None] - P) ** 2, axis=0) / base)


def curva_cv(prever_grade, X, y, folds, n_jobs: int = 1) -> np.ndarray:
    """R² de validação (%) de cada fold, para uma grade de valores de um hiperparâmetro.
    `prever_grade(Xfit, yfit, Xval)` devolve as previsões n_val × m, uma coluna por valor da grade.
    Em cada fold, o R² compara o erro quadrático médio com o de prever a média do pedaço de ajuste,
    para que pregões mais ou menos agitados pesem igual. Devolve uma matriz folds × m.
    Com n_jobs > 1 (ou −1, todos os núcleos), os folds são ajustados em paralelo, com o mesmo resultado."""
    X, y = np.asarray(X), np.asarray(y)
    if n_jobs == 1:
        return np.array([_r2_fold(prever_grade, X, y, fit, val) for fit, val in folds])
    from joblib import Parallel, delayed
    return np.array(Parallel(n_jobs=n_jobs)(delayed(_r2_fold)(prever_grade, X, y, fit, val) for fit, val in folds))


def resumo_cv(por_fold: np.ndarray):
    """Média entre os folds e erro-padrão dessa média (desvio-padrão entre folds / √k)."""
    return por_fold.mean(0), por_fold.std(0, ddof=1) / np.sqrt(len(por_fold))


def regra_1ep(media, ep, ordem) -> int:
    """Regra de um erro-padrão (ISLP, 6.1.3): entre os valores da grade cujo R² médio fica a até um
    erro-padrão do melhor, escolhe o mais simples. `ordem` lista os índices do mais simples ao mais complexo."""
    i = int(np.argmax(media))
    return next(j for j in ordem if media[j] >= media[i] - ep[i])

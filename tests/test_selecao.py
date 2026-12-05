"""Algoritmos do cap. 6 conferidos contra implementações de referência (força bruta, scikit-learn)."""

import itertools

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression, Ridge

from src.selecao import (Padronizacao, coefs_subconjunto, criterios, melhor_subconjunto, pcr, pls, prever,
                         ridge_caminho, stepwise_frente, stepwise_tras)


@pytest.fixture
def dados():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 6)) * [1, 5, 0.1, 2, 1, 3] + [0, 10, -1, 0, 4, 0]
    X[:, 5] = X[:, 0] + 0.3 * X[:, 5]                       # duas features correlacionadas
    y = 1.5 * X[:, 0] - 0.4 * X[:, 1] + 3 * X[:, 3] + rng.normal(size=200)
    return X, y


def rss_ols(X, y, cols):
    if not cols:
        return float(np.sum((y - y.mean()) ** 2))
    m = LinearRegression().fit(X[:, cols], y)
    return float(np.sum((y - m.predict(X[:, cols])) ** 2))


def test_melhor_subconjunto_bate_com_forca_bruta(dados):
    X, y = dados
    conjuntos, rss = melhor_subconjunto(X, y)
    for k in range(X.shape[1] + 1):
        bruta = min(itertools.combinations(range(X.shape[1]), k), key=lambda s: rss_ols(X, y, list(s)))
        assert set(conjuntos[k]) == set(bruta)
        assert rss[k] == pytest.approx(rss_ols(X, y, list(bruta)), rel=1e-9)


def test_stepwise_frente_e_tras(dados):
    X, y = dados
    ordem, rss = stepwise_frente(X, y)
    corr = [abs(np.corrcoef(X[:, j], y)[0, 1]) for j in range(X.shape[1])]
    assert ordem[0] == int(np.argmax(corr))                 # o 1º passo é a feature mais correlacionada
    assert np.all(np.diff(rss) <= 1e-9)
    conjuntos, rss_t = stepwise_tras(X, y)
    assert rss[-1] == pytest.approx(rss_t[-1]) == pytest.approx(rss_ols(X, y, list(range(6))))
    for k in range(len(conjuntos) - 1):                     # conjuntos encaixados
        assert set(conjuntos[k]) <= set(conjuntos[k + 1])


def test_coefs_subconjunto_e_prever(dados):
    X, y = dados
    pad, b = coefs_subconjunto(X, y, [0, 3])
    ref = LinearRegression().fit(X[:, [0, 3]], y)
    assert np.allclose(prever(pad, b, X), ref.predict(X[:, [0, 3]]))
    assert b[1] == b[2] == 0


def test_ridge_bate_com_scikit_learn(dados):
    X, y = dados
    lambdas = [0.0, 0.01, 1.0]
    pad, B = ridge_caminho(X, y, lambdas)
    Xs = Padronizacao(X).x(X)
    for i, lam in enumerate(lambdas):
        ref = Ridge(alpha=len(y) * lam).fit(Xs, y)
        assert np.allclose(B[:, i], ref.coef_, atol=1e-8)
        assert np.allclose(prever(pad, B[:, i], X), ref.predict(Xs))


def test_pcr_com_todas_as_componentes_e_mqo(dados):
    X, y = dados
    pad, B, var = pcr(X, y)
    assert var.sum() == pytest.approx(1)
    assert np.allclose(prever(pad, B[:, -1], X), LinearRegression().fit(X, y).predict(X))


def test_pls_bate_com_scikit_learn(dados):
    X, y = dados
    pad, B = pls(X, y, 4)
    Xs = Padronizacao(X).x(X)
    for m in range(1, 5):
        ref = PLSRegression(n_components=m, scale=False).fit(Xs, y)
        assert np.allclose(prever(pad, B[:, m - 1], X), ref.predict(Xs).ravel(), atol=1e-8)


def test_criterios_penalizam_tamanho():
    rss = np.array([100.0, 60.0, 59.9])
    c = criterios(rss, n=50, sigma2=1.0, tss=100.0)
    assert np.argmin(c["Cp"]) == 1 and np.argmin(c["BIC"]) == 1
    assert c["R² ajustado"][0] == pytest.approx(0)
    assert np.argmin(c["AIC"]) == np.argmin(c["Cp"])        # proporcionais na regressão linear

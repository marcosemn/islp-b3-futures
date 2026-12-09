import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.arvores import alfas_de_corte, folhas_podada, prever_podada


def _dados(n=600, semente=0):
    rng = np.random.default_rng(semente)
    X = rng.normal(size=(n, 4))
    y = np.sin(2 * X[:, 0]) + X[:, 1] * (X[:, 2] > 0) + rng.normal(scale=0.7, size=n)
    return X, y


def _alfas_entre(caminho):
    # valores de α entre os pontos da sequência de poda, para não depender de empates
    a = np.unique(caminho.ccp_alphas)
    return np.r_[0.0, (a[:-1] + a[1:]) / 2, a[-1] * 1.5]


def test_regressao_igual_ao_ccp_alpha_do_sklearn():
    X, y = _dados()
    base = dict(min_samples_leaf=5, random_state=0)
    arvore = DecisionTreeRegressor(**base).fit(X, y)
    alfas = _alfas_entre(arvore.cost_complexity_pruning_path(X, y))[::3]
    previsto = prever_podada(arvore, X, alfas)
    folhas = folhas_podada(arvore, alfas)
    for j, a in enumerate(alfas):
        podada = DecisionTreeRegressor(ccp_alpha=a, **base).fit(X, y)
        np.testing.assert_allclose(previsto[:, j], podada.predict(X))
        assert folhas[j] == podada.get_n_leaves()


@pytest.mark.parametrize("criterio", ["gini", "entropy"])
def test_classificacao_igual_ao_ccp_alpha_do_sklearn(criterio):
    X, y = _dados(semente=1)
    rotulo = (y > 0).astype(int)
    base = dict(criterion=criterio, min_samples_leaf=5, random_state=0)
    arvore = DecisionTreeClassifier(**base).fit(X, rotulo)
    alfas = _alfas_entre(arvore.cost_complexity_pruning_path(X, rotulo))[::3]
    previsto = prever_podada(arvore, X, alfas, coluna=1)
    for j, a in enumerate(alfas):
        podada = DecisionTreeClassifier(ccp_alpha=a, **base).fit(X, rotulo)
        np.testing.assert_allclose(previsto[:, j], podada.predict_proba(X)[:, 1])


def test_alfas_de_corte_folhas_e_raiz():
    X, y = _dados(n=300)
    arvore = DecisionTreeRegressor(min_samples_leaf=10, random_state=0).fit(X, y)
    corte = alfas_de_corte(arvore)
    folha = arvore.tree_.children_left == -1
    assert np.all(corte[folha] == 0)
    # com α acima do maior corte, só sobra a raiz: a previsão é a média de y
    alfa_max = corte[np.isfinite(corte)].max() * 2
    np.testing.assert_allclose(prever_podada(arvore, X, [alfa_max])[:, 0], y.mean())
    assert folhas_podada(arvore, [alfa_max])[0] == 1

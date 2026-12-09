"""Esquemas de validação cruzada: partições corretas e nenhum uso do futuro no walk-forward."""

import numpy as np
import pandas as pd

from src.validacao import curva_cv, folds_minutos, folds_pregoes, folds_walk_forward, r2, regra_1ep

DIAS = np.repeat(pd.date_range("2026-11-02", periods=7, freq="1D").to_numpy(), 4)


def test_folds_minutos_particionam():
    folds = folds_minutos(len(DIAS), 5, semente=1)
    vals = np.sort(np.concatenate([v for _, v in folds]))
    assert np.array_equal(vals, np.arange(len(DIAS)))
    for fit, val in folds:
        assert not set(fit) & set(val)


def test_folds_pregoes_nao_partem_pregao_e_embargo_tira_o_seguinte():
    for fit, val in folds_pregoes(DIAS, 3):
        assert not set(DIAS[fit]) & set(DIAS[val])
    fit, val = folds_pregoes(DIAS, 3, embargo=1)[0]
    seguinte = np.unique(DIAS)[len(np.unique(DIAS[val]))]
    assert seguinte not in set(DIAS[fit])


def test_walk_forward_so_ajusta_com_o_passado():
    for fit, val in folds_walk_forward(DIAS, 2):
        assert DIAS[fit].max() < DIAS[val].min()
        assert len(np.unique(DIAS[val])) == 1


def test_r2_e_curva_cv():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2(y, y, y.mean()) == 100
    assert r2(y, np.full(4, y.mean()), y.mean()) == 0
    X = np.arange(12.0)[:, None]
    yy = 2 * X[:, 0]
    folds = folds_minutos(12, 3, semente=0)
    curva = curva_cv(lambda Xf, yf, Xv: np.column_stack([np.full(len(Xv), yf.mean()), 2 * Xv[:, 0]]), X, yy, folds)
    assert curva.shape == (3, 2)
    assert np.allclose(curva[:, 1], 100)


def test_regra_1ep_escolhe_o_mais_simples_dentro_de_um_erro_padrao():
    media = np.array([5.0, 9.0, 10.0, 10.2])
    ep = np.array([0.5, 0.5, 0.5, 0.5])
    assert regra_1ep(media, ep, ordem=[0, 1, 2, 3]) == 2


def test_curva_cv_em_paralelo_da_o_mesmo_resultado():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 2))
    y = X[:, 0] + rng.normal(size=60)
    folds = folds_minutos(60, 4, semente=2)
    prever = lambda Xf, yf, Xv: np.column_stack([np.full(len(Xv), yf.mean()), Xv @ np.linalg.lstsq(Xf, yf, rcond=None)[0]])
    np.testing.assert_allclose(curva_cv(prever, X, y, folds, n_jobs=2), curva_cv(prever, X, y, folds))

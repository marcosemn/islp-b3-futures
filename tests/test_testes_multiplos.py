import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.testes_multiplos import (estatisticas_pareadas, fdr_reamostragem, grade, max_t_degraus, mistura_dois_grupos,
                                  p_ajustados, reality_check_spa, rejeitar, sharpe_deflacionado, tweedie_nucleo)


def test_grade_poe_cada_minuto_no_lugar_e_zera_o_resto():
    idx = pd.to_datetime(["2026-10-20 09:00", "2026-10-20 09:02", "2026-10-21 18:29", "2026-10-22 09:01"])
    s = pd.Series([1.0, np.nan, -2.0, 5.0], index=idx)
    g = grade(s, [pd.Timestamp("2026-10-20"), pd.Timestamp("2026-10-21")])
    assert g.shape == (2, 570)
    assert g[0, 0] == 1.0 and g[0, 2] == 0.0 and g[1, 569] == -2.0
    assert g.sum() == -1.0                      # o pregão fora da lista não entra


@pytest.mark.parametrize("metodo,sm", [("bonferroni", "bonferroni"), ("holm", "holm"), ("bh", "fdr_bh")])
def test_rejeicoes_e_p_ajustados_iguais_ao_statsmodels(metodo, sm):
    rng = np.random.default_rng(1)
    for _ in range(10):
        p = np.concatenate([rng.uniform(size=30), rng.uniform(0, 0.01, size=10)])
        rng.shuffle(p)
        # uma chamada por sorteio (o Holm do statsmodels leva cerca de 80 ms): as decisões a 5% vêm dela,
        # e as a 10%, do p ajustado que ela devolve
        rej_sm, aj_sm, _, _ = multipletests(p, 0.05, sm)
        assert np.array_equal(rejeitar(p, 0.05, metodo), rej_sm)
        assert np.array_equal(rejeitar(p, 0.1, metodo), aj_sm <= 0.1)
        assert np.allclose(p_ajustados(p, metodo), aj_sm)


def test_rejeicoes_vetorizadas_nas_linhas():
    rng = np.random.default_rng(2)
    P = rng.uniform(0, 0.05, size=(20, 15))
    R = rejeitar(P, 0.05, "bh")
    assert R.shape == P.shape
    assert all(np.array_equal(R[i], multipletests(P[i], 0.05, "fdr_bh")[0]) for i in range(20))


def test_exemplos_do_livro_bonferroni_e_holm():
    # gestores de fundos do laboratório: Bonferroni rejeita só o 1º; Holm, o 1º e o 3º
    p = np.array([0.006, 0.918, 0.012, 0.601, 0.756])
    assert rejeitar(p, 0.05, "bonferroni").tolist() == [True, False, False, False, False]
    assert rejeitar(p, 0.05, "holm").tolist() == [True, False, True, False, False]


def test_estatisticas_pareadas_na_identidade_sao_os_testes_t():
    rng = np.random.default_rng(3)
    n, u = 6, 40
    S = np.sign(rng.normal(size=(n, u)))
    F = rng.normal(size=(n, u))
    Mk = (rng.uniform(size=(n, u)) > 0.1).astype(float)
    S, F = S * Mk, F * Mk
    C, Q, N = (S @ F.T)[None], (np.abs(S) @ (F ** 2).T)[None], (Mk @ Mk.T)[None]
    tp, tm = estatisticas_pareadas(C, Q, N, np.arange(n))
    diario = (S * F).sum(1)
    assert np.isclose(tp[0, 0], stats.ttest_1samp(diario, 0)[0])
    assert np.isclose(tm[0, 0], stats.ttest_1samp((S * F)[Mk > 0], 0)[0])
    # um pareamento trocado usa o sinal de outro pregão
    perm = np.roll(np.arange(n), 1)
    tp2, _ = estatisticas_pareadas(C, Q, N, perm[None])
    assert np.isclose(tp2[0, 0], stats.ttest_1samp((S[perm] * F).sum(1), 0)[0])


def test_max_t_degraus_igual_ao_laco_e_ao_p_de_permutacao():
    rng = np.random.default_rng(4)
    B, m = 500, 8
    nulo = rng.normal(size=(B, m))
    t = np.array([4.0, 0.3, 2.5, -2.6, 1.0, -0.2, 3.1, 0.0])
    p = max_t_degraus(t, nulo)
    o = np.argsort(-np.abs(t))
    esperado, ant = np.empty(m), 0
    for k, j in enumerate(o):
        mx = np.abs(nulo[:, o[k:]]).max(1)
        ant = max(ant, (1 + (mx >= abs(t[j])).sum()) / (B + 1))
        esperado[j] = ant
    assert np.allclose(p, esperado)
    # com um teste só, é o p-valor de permutação comum
    assert np.isclose(max_t_degraus(t[:1], nulo[:, :1])[0], (1 + (np.abs(nulo[:, 0]) >= 4.0).sum()) / (B + 1))
    # testes idênticos: o ajuste não pune a repetição
    nulo_rep = np.repeat(nulo[:, :1], m, 1)
    assert np.allclose(max_t_degraus(np.full(m, 2.0), nulo_rep), (1 + (np.abs(nulo[:, 0]) >= 2.0).sum()) / (B + 1))


def test_fdr_reamostragem_conta_rejeicoes_e_falsas_esperadas():
    t = np.array([5.0, 3.0, 2.0, 1.0])
    nulo = np.array([[0.5, 2.5, 0.1, 1.5], [3.5, 0.2, 0.3, 0.4]])
    escolha, tab = fdr_reamostragem(t, nulo, 0.35)
    # FDR estimada: 0 (corte 5), 0,25 (3), 0,333 (2) e 0,375 (1); o menor corte com até 0,35 é o 2
    # corte 5: R = 1, V = 0; corte 3: R = 2, V = (0 + 1)/2; corte 2: R = 3, V = (1 + 1)/2; corte 1: R = 4, V = (2 + 1)/2
    assert tab["R"].tolist() == [1, 2, 3, 4]
    assert np.allclose(tab["V"], [0, 0.5, 1.0, 1.5])
    assert escolha["corte"] == 2.0 and escolha["R"] == 3


def _contagens(n, B, semente):
    return np.random.default_rng(semente).multinomial(n, np.full(n, 1 / n), size=B)


def test_reality_check_com_uma_estrategia_e_o_bootstrap_do_t():
    rng = np.random.default_rng(5)
    d = rng.normal(0.3, 1, size=(1, 25))
    cont = _contagens(25, 2000, 6)
    r = reality_check_spa(d, cont)
    mb = cont @ d[0] / 25
    t = np.sqrt(25) * d.mean() / d.std(ddof=1)
    esperado = (1 + (np.sqrt(25) * (mb - d.mean()) / d.std(ddof=1) >= t).sum()) / 2001
    assert np.isclose(r["spa_superior"], esperado) and np.isclose(r["white"], esperado)


def test_spa_ordem_das_versoes_e_poder():
    rng = np.random.default_rng(7)
    cont = _contagens(30, 2000, 8)
    ruido = rng.normal(0, 1, size=(40, 30)) - np.linspace(0, 1.5, 40)[:, None]   # sem nenhuma estratégia boa
    r0 = reality_check_spa(ruido, cont)
    assert r0["spa_inferior"] <= r0["spa_consistente"] <= r0["spa_superior"]
    assert r0["spa_consistente"] > 0.05
    boa = np.vstack([ruido, rng.normal(1.0, 1, size=(1, 30))])                   # uma com Sharpe de 1 por período
    r1 = reality_check_spa(boa, cont)
    assert r1["melhor"] == 40 and r1["spa_consistente"] < 0.01


def test_tweedie_e_mistura_recuperam_o_encolhimento_conhecido():
    rng = np.random.default_rng(9)
    # 80% sem efeito; o resto com μ ~ N(0, 2²); z = μ + N(0, 1)
    mu = np.where(rng.uniform(size=20_000) < 0.8, 0.0, rng.normal(0, 2, size=20_000))
    z = mu + rng.normal(size=mu.size)
    p0, tau, post = mistura_dois_grupos(z)
    assert abs(p0 - 0.8) < 0.03 and abs(tau - 2) < 0.15
    # a média a posteriori verdadeira, nos mesmos pontos
    f0, f1 = 0.8 * stats.norm.pdf(z), 0.2 * stats.norm.pdf(z, 0, np.sqrt(5))
    verdade = f1 / (f0 + f1) * 4 / 5 * z
    assert np.abs(post - verdade).max() < 0.1
    # o núcleo, sem supor a forma dos μ: com μ ~ N(0, 2²), a média a posteriori é 0,8·z
    mu = rng.normal(0, 2, size=20_000)
    z = mu + rng.normal(size=mu.size)
    pts = np.array([-3.0, -1.5, 1.5, 3.0])
    assert np.allclose(tweedie_nucleo(z, em=pts), 0.8 * pts, atol=0.15)


def test_sharpe_deflacionado_aproxima_o_maximo_de_normais():
    rng = np.random.default_rng(10)
    maximo = rng.normal(size=(20_000, 100)).max(1).mean()                      # cerca de 2,51
    sr0, _ = sharpe_deflacionado(0.0, 50, 100, 1.0)
    assert abs(sr0 / maximo - 1) < 0.02
    # um Sharpe igual ao esperado por sorte tem probabilidade de 1/2
    assert np.isclose(sharpe_deflacionado(sr0, 50, 100, 1.0)[1], 0.5)

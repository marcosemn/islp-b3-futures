import numpy as np
import pandas as pd

from sklearn.metrics import adjusted_rand_score

from src.nao_supervisionado import ari_permutacoes, matriz_dias, preencher_matriz


def barras(dia, horarios, closes):
    idx = pd.DatetimeIndex([pd.Timestamp(f"{dia} {h}") for h in horarios])
    return pd.DataFrame({"close": np.asarray(closes, float)}, index=idx)


def log_vol(*retornos_bps):
    return 0.5 * np.log(np.mean(np.square(retornos_bps)))


def test_log_da_volatilidade_por_janela():
    # janelas de 2 minutos: 09:00 e 09:01, 09:02 e 09:03, 09:04 e 09:05; o retorno da barra das 09:00 não existe
    c = 100 * np.exp(np.cumsum([0, 1e-4, -2e-4, 3e-4, 1e-4, -1e-4]))
    L = matriz_dias(barras("2026-11-02", ["09:00", "09:01", "09:02", "09:03", "09:04", "09:05"], c), largura=2,
                    inicio="09:00", fim="09:06")
    assert list(L.columns) == ["09:00", "09:02", "09:04"]
    np.testing.assert_allclose(L.iloc[0].to_numpy(), [log_vol(1), log_vol(-2, 3), log_vol(1, -1)], atol=1e-9)


def test_retorno_que_atravessa_a_pausa_nao_entra():
    # pausa de 10 minutos entre 09:01 e 09:11: o salto de 5% não é um retorno de 1 minuto
    c = [100, 100.01, 105, 105.0105]
    L = matriz_dias(barras("2026-11-02", ["09:00", "09:01", "09:11", "09:12"], c), largura=30, inicio="09:00",
                    fim="09:30")
    esperado = log_vol(1e4 * np.log(100.01 / 100), 1e4 * np.log(105.0105 / 105))
    assert np.isclose(L.iloc[0, 0], esperado)


def test_janela_sem_formacao_de_preco_fica_vazia():
    # preço parado de 09:00 a 09:29; depois, um negócio por minuto com movimento
    h = [f"09:{m:02d}" for m in range(60)]
    c = [100.0] * 30 + list(100 * np.exp(np.cumsum(np.tile([1e-4, -1e-4], 15))))
    L = matriz_dias(barras("2026-11-02", h, c), largura=30, inicio="09:00", fim="10:00")
    assert np.isnan(L.iloc[0, 0]) and np.isfinite(L.iloc[0, 1])


def test_relogio_trocado_por_pregao():
    # com atraso de 60 minutos, as 10:00 de Brasília viram a janela das 09:00
    c = 100 * np.exp(np.cumsum([0, 1e-4, -1e-4]))
    b = barras("2026-10-29", ["10:00", "10:01", "10:02"], c)
    L = matriz_dias(b, largura=30, inicio="09:00", fim="09:30", atraso_min={pd.Timestamp("2026-10-29"): 60})
    assert np.isclose(L.iloc[0, 0], log_vol(1, -1))


def test_preencher_recupera_matriz_de_posto_baixo():
    rng = np.random.default_rng(0)
    X = 2.0 + np.outer(rng.normal(size=30), rng.normal(size=8))      # médias das colunas + posto 1
    Xm = X.copy()
    falta = rng.random(X.shape) < 0.15
    Xm[falta] = np.nan
    P, voltas = preencher_matriz(Xm, M=1, tol=1e-12, max_iter=5000)
    assert voltas > 1
    np.testing.assert_allclose(P[~falta], X[~falta])                 # as observadas não mudam
    np.testing.assert_allclose(P[falta], X[falta], atol=1e-4)


def test_preencher_com_m_zero_usa_as_medias_das_colunas():
    X = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 6.0]])
    P, voltas = preencher_matriz(X, M=0)
    np.testing.assert_allclose(P, [[1.0, 5.0], [3.0, 4.0], [2.0, 6.0]])
    assert voltas == 0



def test_metades_de_minutos_pares_e_impares():
    # janela de 6 minutos: os retornos das 09:02 e 09:04 (pares) e das 09:01, 09:03 e 09:05 (ímpares)
    ret = [1e-4, -2e-4, 3e-4, 1e-4, -1e-4]
    c = 100 * np.exp(np.cumsum([0] + ret))
    b = barras("2026-11-02", ["09:00", "09:01", "09:02", "09:03", "09:04", "09:05"], c)
    bps = 1e4 * np.array(ret)
    pares = matriz_dias(b, largura=6, inicio="09:00", fim="09:06", paridade=0)
    impares = matriz_dias(b, largura=6, inicio="09:00", fim="09:06", paridade=1)
    np.testing.assert_allclose(pares.iloc[0, 0], log_vol(bps[1], bps[3]), atol=1e-9)
    np.testing.assert_allclose(impares.iloc[0, 0], log_vol(bps[0], bps[2], bps[4]), atol=1e-9)

def test_ari_das_permutacoes_igual_ao_do_scikit_learn():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, 22), rng.integers(5, 8, 22)
    perms = np.array([rng.permutation(22) for _ in range(30)])
    esperado = [adjusted_rand_score(a[p], b) for p in perms]
    np.testing.assert_allclose(ari_permutacoes(a, b, perms), esperado, atol=1e-12)
    np.testing.assert_allclose(ari_permutacoes(b, b, np.arange(22)[None]), 1.0)

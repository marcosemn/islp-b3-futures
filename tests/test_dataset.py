"""Conjunto de modelagem dos capítulos 2 a 5: sem look-ahead e com divisão por data."""

import numpy as np
import pandas as pd
import pytest

from src.dataset import FEATURES, dividir, montar
from src.features import time_bars


@pytest.fixture
def barras():
    """Barras de 1 minuto de dois pregões, com uma pausa de 10 minutos no primeiro."""
    rng = np.random.default_rng(0)
    minutos = (list(pd.date_range("2026-11-17 09:00", periods=8, freq="1min"))
               + list(pd.date_range("2026-11-17 09:18", periods=8, freq="1min"))
               + list(pd.date_range("2026-11-18 09:00", periods=8, freq="1min")))
    precos = 100 + np.cumsum(rng.choice([-0.5, 0.5], len(minutos)))
    negocios = pd.DataFrame({"ts": minutos, "price": precos, "qty": rng.integers(1, 5, len(minutos)),
                             "buyer": "1", "seller": "2"})
    return time_bars(negocios)


def test_alvo_e_o_retorno_do_minuto_seguinte(barras):
    d = montar(barras)
    for t, linha in d.iterrows():
        seguinte = barras.index[barras.index.get_loc(t) + 1]
        assert linha["fwd"] == pytest.approx(barras.loc[seguinte, "ret"] * 1e4)


def test_features_so_usam_o_passado_do_mesmo_trecho(barras):
    # Como o retorno é vazio no 1º minuto de cada trecho, uma defasagem que atravessasse trechos
    # ainda seria descartada aqui. O vazamento de defasagens é testado direto na função
    # (test_features.py::test_add_lags_nao_atravessa_trechos).
    d = montar(barras)
    for t, linha in d.iterrows():
        i = barras.index.get_loc(t)
        assert linha["ret"] == pytest.approx(barras["ret"].iloc[i] * 1e4)
        assert linha["ret_l1"] == pytest.approx(barras["ret"].iloc[i - 1] * 1e4)
        assert linha["abs_ret_l2"] == pytest.approx(abs(barras["ret"].iloc[i - 2]) * 1e4)
        # o minuto e as duas defasagens estão no mesmo trecho (nada de antes da pausa ou da noite)
        assert (t - barras.index[i - 2]) == pd.Timedelta("2min")
    assert not d[FEATURES + ["fwd", "abs_fwd"]].isna().any().any()


def test_minutos_sem_historico_ou_sem_futuro_ficam_de_fora(barras):
    d = montar(barras)
    inicios = [pd.Timestamp("2026-11-17 09:00"), pd.Timestamp("2026-11-17 09:18"), pd.Timestamp("2026-11-18 09:00")]
    fins = [pd.Timestamp("2026-11-17 09:07"), pd.Timestamp("2026-11-17 09:25"), pd.Timestamp("2026-11-18 09:07")]
    for inicio in inicios:                                   # sem retorno e sem duas defasagens
        assert not any(inicio <= t < inicio + pd.Timedelta("3min") for t in d.index)
    for fim in fins:                                         # sem minuto seguinte no mesmo trecho
        assert fim not in d.index


def test_dividir_por_data():
    idx = pd.date_range("2026-11-02 10:00", periods=10, freq="1D")
    dados = {"WDO": pd.DataFrame({"x": range(10)}, index=idx)}
    treino, teste = dividir(dados, frac_treino=0.7)
    assert len(treino["WDO"]) == 7 and len(teste["WDO"]) == 3
    assert treino["WDO"].index.max() < teste["WDO"].index.min()


def test_alvo_de_contagem_e_o_numero_de_negocios_do_minuto_seguinte():
    # minuto i tem i+1 negócios, para que cada minuto tenha uma contagem diferente
    rng = np.random.default_rng(1)
    ts = [m + pd.Timedelta(seconds=s) for i, m in enumerate(pd.date_range("2026-11-17 09:00", periods=8, freq="1min"))
          for s in range(i + 1)]
    negocios = pd.DataFrame({"ts": ts, "price": 100 + np.cumsum(rng.choice([-0.5, 0.5], len(ts))),
                             "qty": 1, "buyer": "1", "seller": "2"})
    barras = time_bars(negocios)
    d = montar(barras)
    assert len(d) > 0
    for t, linha in d.iterrows():
        seguinte = barras.index[barras.index.get_loc(t) + 1]
        assert linha["negocios_fwd"] == barras.loc[seguinte, "n_trades"] == barras.loc[t, "n_trades"] + 1


def _negocios(dias, semente, n_por_minuto=3):
    """Negócios sintéticos de vários pregões (09:00 a 09:39), com preço, quantidade e corretoras."""
    rng = np.random.default_rng(semente)
    linhas = []
    for dia in dias:
        for m in pd.date_range(f"{dia} 09:00", periods=40, freq="1min"):
            for s in range(n_por_minuto):
                linhas.append({"ts": m + pd.Timedelta(seconds=10 * s), "qty": int(rng.integers(1, 600)),
                               "buyer": str(rng.integers(1, 3)), "seller": str(rng.integers(1, 3))})
    neg = pd.DataFrame(linhas)
    neg["price"] = 100 + np.cumsum(rng.choice([-0.5, 0.0, 0.5], len(neg)))
    return neg


def test_ampliado_tem_as_linhas_de_montar_e_nenhuma_feature_usa_o_futuro():
    from src.dataset import CANDIDATAS, EXTRAS, montar_ampliado
    CANDIDATAS = CANDIDATAS + EXTRAS
    dias = ["2026-11-17", "2026-11-18"]
    neg_a, neg_b = _negocios(dias, 1), _negocios(dias, 2)
    d = montar_ampliado(time_bars(neg_a), time_bars(neg_b))
    assert d.index.equals(montar(time_bars(neg_a)).index)
    assert not d[CANDIDATAS].isna().any().any()
    # muda tudo o que acontece depois do minuto do corte, nos dois ativos: as features até ele não podem mudar
    corte = pd.Timestamp("2026-11-18 09:20")
    depois_a = neg_a["ts"] >= corte + pd.Timedelta("1min")
    depois_b = neg_b["ts"] >= corte + pd.Timedelta("1min")
    rng = np.random.default_rng(9)
    neg_a2, neg_b2 = neg_a.copy(), neg_b.copy()
    neg_a2.loc[depois_a, "price"] += rng.choice([-2.0, 3.0], depois_a.sum())
    neg_a2.loc[depois_a, "qty"] *= 7
    neg_b2.loc[depois_b, "price"] -= rng.choice([1.5, 4.0], depois_b.sum())
    d2 = montar_ampliado(time_bars(neg_a2), time_bars(neg_b2))
    ate = d.index <= corte
    pd.testing.assert_frame_equal(d.loc[ate, CANDIDATAS], d2.loc[ate, CANDIDATAS])
    assert not d.loc[~ate, "ret"].equals(d2.loc[~ate, "ret"])       # o teste de fato mudou o futuro


def test_ampliado_outro_ativo_e_faixas():
    from src.dataset import GRUPOS, montar_ampliado
    dias = ["2026-11-17"]
    ba, bb = time_bars(_negocios(dias, 3)), time_bars(_negocios(dias, 4))
    d = montar_ampliado(ba, bb)
    t = d.index[5]
    assert d.loc[t, "ret_outro"] == pytest.approx(bb.loc[t, "ret"] * 1e4)
    assert d.loc[t, "imbalance_outro"] == pytest.approx(bb.loc[t, "imbalance"])
    assert d.loc[t, "abs_ret_outro_l1"] == pytest.approx(abs(bb["ret"].iloc[bb.index.get_loc(t) - 1]) * 1e4)
    faixas = d[GRUPOS["horário"][1:]]
    assert faixas.sum(axis=1).le(1).all()
    assert faixas.loc[d.index < pd.Timestamp("2026-11-17 09:30")].eq(0).all().all()   # referência: 09:00-09:30
    assert faixas.loc[d.index >= pd.Timestamp("2026-11-17 09:30"), "faixa_1"].eq(1).all()


def test_volatilidade_futura_usa_so_os_proximos_minutos_do_mesmo_trecho():
    from src.dataset import montar_ampliado
    neg = _negocios(["2026-11-17", "2026-11-18"], 5)
    barras = time_bars(neg)
    d = montar_ampliado(barras, time_bars(_negocios(["2026-11-17", "2026-11-18"], 6)))
    ret = barras["ret"] * 1e4
    for t in d.index[:50]:
        i = barras.index.get_loc(t)
        prox = barras.index[i + 1: i + 6]
        if len(prox) == 5 and (prox.normalize() == t.normalize()).all():
            assert d.loc[t, "vol_fwd_5"] == pytest.approx(np.sqrt(np.mean(ret.iloc[i + 1: i + 6] ** 2)))
    ultimo = d.index[d.index.normalize() == pd.Timestamp("2026-11-17")][-1]
    assert np.isnan(d.loc[ultimo, "vol_fwd_5"])            # não atravessa a noite


def test_minuto_ny_acompanha_o_horario_de_verao_dos_eua():
    from src.dataset import minutos_desde_abertura_ny
    # os EUA saíram do horário de verão em 01/11/2026; o horário de Brasília não muda
    idx = pd.DatetimeIndex(["2026-10-30 09:00", "2026-10-30 10:30", "2026-11-03 10:30", "2026-11-03 11:30",
                            "2027-03-15 10:30"])
    assert minutos_desde_abertura_ny(idx).tolist() == [-90, 0, -60, 0, 0]

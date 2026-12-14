import numpy as np
import pandas as pd
import pytest
from lifelines.statistics import logrank_test
from scipy.integrate import quad

from src.sobrevivencia import (logrank_e_escore, simular_toque_em_barras, sobrevivencia_browniano, tempo_ate_toque,
                               variancia_realizada)


def barras(horarios, high=None, low=None, close=100.0):
    idx = pd.DatetimeIndex([pd.Timestamp("2026-11-02 " + h) for h in horarios])
    n = len(idx)
    b = pd.DataFrame({"close": np.full(n, close), "high": np.full(n, close), "low": np.full(n, close)}, index=idx)
    for k, v in (high or {}).items():
        b.loc[pd.Timestamp("2026-11-02 " + k), "high"] = v
    for k, v in (low or {}).items():
        b.loc[pd.Timestamp("2026-11-02 " + k), "low"] = v
    return b


def test_toque_para_cima_e_censura_no_fim_do_trecho():
    b = barras(["09:00", "09:01", "09:02", "09:03", "09:04", "09:05"], high={"09:03": 102})
    r = tempo_ate_toque(b, 2.0)
    assert r.loc["2026-11-02 09:00"].tolist() == [3.0, True, 5.0]
    # depois do toque não há outro: a entrada das 09:03 fica censurada no fim do trecho
    assert r.loc["2026-11-02 09:03"].tolist() == [2.0, False, 2.0]
    assert r.loc["2026-11-02 09:05", "censura"] == 0


def test_toque_para_baixo_e_distancia_exata_conta():
    b = barras(["09:00", "09:01", "09:02"], low={"09:02": 98})
    r = tempo_ate_toque(b, 2.0)
    assert r.loc["2026-11-02 09:00", "evento"] and r.loc["2026-11-02 09:00", "tempo"] == 2


def test_a_propria_barra_da_entrada_nao_conta():
    b = barras(["09:00", "09:01"], high={"09:00": 110})
    r = tempo_ate_toque(b, 2.0)
    assert not r.loc["2026-11-02 09:00", "evento"]


def test_tempo_de_relogio_e_pausa_corta_o_trecho():
    # sem barra às 09:02 (minuto sem negócio): o tempo conta o relógio; depois das 09:03, uma pausa de 9 minutos
    b = barras(["09:00", "09:01", "09:03", "09:12", "09:13"], high={"09:03": 103, "09:13": 103})
    r = tempo_ate_toque(b, 2.0)
    assert r.loc["2026-11-02 09:01"].tolist() == [2.0, True, 2.0]
    # a entrada das 09:03 não vê o toque das 09:13, que está em outro trecho
    assert r.loc["2026-11-02 09:03"].tolist() == [0.0, False, 0.0]
    assert r.loc["2026-11-02 09:12"].tolist() == [1.0, True, 1.0]


def test_distancia_por_barra():
    b = barras(["09:00", "09:01", "09:02", "09:03"], high={"09:02": 102, "09:03": 105})
    # constante por barra dá o mesmo que o número
    assert tempo_ate_toque(b, np.full(4, 2.0)).equals(tempo_ate_toque(b, 2.0))
    # a entrada das 09:00 com distância 4 só toca às 09:03; a das 09:01, com 2, às 09:02; NaN nunca toca
    r = tempo_ate_toque(b, np.array([4.0, 2.0, np.nan, 1.0]))
    assert r.loc["2026-11-02 09:00"].tolist() == [3.0, True, 3.0]
    assert r.loc["2026-11-02 09:01"].tolist() == [1.0, True, 2.0]
    assert r.loc["2026-11-02 09:02"].tolist() == [1.0, False, 1.0]


def test_variancia_realizada_no_trecho():
    # fechamentos 100, 101, 100, 102 e, depois de uma pausa, 103 (outro trecho)
    b = barras(["09:00", "09:01", "09:02", "09:03", "09:20"])
    b["close"] = [100.0, 101.0, 100.0, 102.0, 103.0]
    r2 = (1e4 * np.diff(np.log(b["close"].to_numpy()))) ** 2
    v = variancia_realizada(b, np.array([3.0, 1.0, 1.0, 0.0, 0.0]))
    assert v[0] == pytest.approx(r2[0] + r2[1] + r2[2])
    assert v[1] == pytest.approx(r2[1]) and v[2] == pytest.approx(r2[2])
    # o retorno das 09:03 às 09:20 atravessa a pausa e nunca entra
    assert v[3] == 0 and v[4] == 0
    with pytest.raises(AssertionError):
        variancia_realizada(b, np.array([5.0, 0, 0, 0, 0]))     # 09:05 não é uma barra


def test_simulacao_em_barras_reproduz_a_formula():
    rho = 0.04
    s = simular_toque_em_barras(rho, 20000, 200, semente=3)
    # o minuto do toque é exato: P(tempo > m) é a curva do browniano no fim do minuto m
    for m in [5, 15, 30]:
        assert (s["tempo"] > m).mean() == pytest.approx(sobrevivencia_browniano(m, np.sqrt(rho), 1.0), abs=0.012)
    # com muitos minutos até o toque, a variância realizada até o toque se aproxima de T₁ (mediana 0,7575)
    fino = simular_toque_em_barras(0.004, 4000, 1500, semente=4)
    assert fino["evento"].mean() > 0.99
    assert np.median(fino["z"]) == pytest.approx(0.7575, abs=0.04)


def test_browniano_extremos_e_continuidade():
    assert sobrevivencia_browniano(0.0, 1.0, 1.0) == 1.0
    t = np.linspace(0, 20, 400)
    s = sobrevivencia_browniano(t, 1.0, 1.0)
    assert np.all(np.diff(s) <= 1e-12) and s[-1] < 1e-8
    # as duas fórmulas se encontram em u = 1
    assert abs(sobrevivencia_browniano(1 - 1e-9, 1.0, 1.0) - sobrevivencia_browniano(1.0, 1.0, 1.0)) < 1e-8


def test_browniano_escala_e_media():
    # o tempo escala com (distancia/sigma)²: dobrar sigma divide o tempo por 4
    assert np.isclose(sobrevivencia_browniano(40.0, 2.0, 10.0), sobrevivencia_browniano(10.0, 4.0, 10.0))
    # E[T] = distancia²/sigma²
    media = quad(lambda t: sobrevivencia_browniano(t, 3.0, 12.0), 0, 400, limit=200)[0]
    assert media == pytest.approx(16.0, rel=1e-6)


def test_browniano_contra_simulacao():
    rng = np.random.default_rng(0)
    dt, passos = 1e-3, 1500
    caminhos = np.cumsum(rng.normal(0, np.sqrt(dt), size=(4000, passos)), axis=1)
    saiu = np.abs(caminhos) >= 1
    sobrevive = ~saiu[:, : int(0.5 / dt)].any(1)
    # a simulação observa o caminho só nos passos, então sai um pouco depois: tolerância de 0,03
    assert sobrevive.mean() == pytest.approx(sobrevivencia_browniano(0.5, 1.0, 1.0), abs=0.03)


def test_logrank_igual_ao_lifelines_e_ao_escore_sem_empates():
    rng = np.random.default_rng(1)
    n = 400
    grupo = rng.random(n) < 0.5
    tempo = rng.exponential(np.where(grupo, 1.0, 1.4))
    evento = rng.random(n) < 0.8
    r = logrank_e_escore(tempo, evento, grupo)
    ref = logrank_test(tempo[grupo], tempo[~grupo], evento[grupo], evento[~grupo]).test_statistic
    assert r["qui2_logrank"] == pytest.approx(ref, rel=1e-9)
    # sem empates, o fator de correção vale 1 e os dois testes coincidem
    assert r["qui2_escore_cox"] == pytest.approx(r["qui2_logrank"], rel=1e-9)


def test_logrank_com_empates():
    rng = np.random.default_rng(2)
    n = 600
    grupo = rng.random(n) < 0.4
    tempo = np.ceil(rng.exponential(np.where(grupo, 5.0, 7.0)))   # tempos inteiros: muitos empates
    evento = rng.random(n) < 0.85
    r = logrank_e_escore(tempo, evento, grupo)
    ref = logrank_test(tempo[grupo], tempo[~grupo], evento[grupo], evento[~grupo]).test_statistic
    assert r["qui2_logrank"] == pytest.approx(ref, rel=1e-9)
    # com empates, a variância de Breslow é maior, e o qui-quadrado do escore, um pouco menor
    assert r["qui2_escore_cox"] < r["qui2_logrank"]

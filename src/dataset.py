"""Conjunto de modelagem dos capítulos 2 a 7: features conhecidas no fechamento do minuto t
e alvos do minuto t+1, com a mesma divisão treino/teste em todos os capítulos.

`carregar()` dá as 9 features dos caps. 2 a 5; `carregar_ampliado()` acrescenta as dezenas de
features candidatas do cap. 6 em diante (CANDIDATAS), nas mesmas linhas."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import add_forward_return, add_lags, trading_segments
from src.pipeline import PROCESSED_DIR, load

# Tudo conhecido no fechamento do minuto t (retornos em bps)
FEATURES = ["ret", "ret_l1", "ret_l2", "abs_ret", "abs_ret_l1", "abs_ret_l2", "imbalance", "log_vol", "minuto"]
# Alvos do minuto t+1: direção (fwd) e intensidade (abs_fwd), em bps, e número de negócios (contagem, cap. 4)
ALVOS = ["fwd", "abs_fwd", "negocios_fwd"]


def montar(barras: pd.DataFrame) -> pd.DataFrame:
    """Features e alvos para as barras de 1 minuto de um ativo (sem a coluna root).
    Defasagens e alvos não atravessam a noite nem os leilões (trading_segments)."""
    b = add_forward_return(barras, 1)
    b["ret"] = b["ret"] * 1e4
    b["fwd"] = b["fwd_ret_1"] * 1e4
    b["abs_ret"], b["abs_fwd"] = b["ret"].abs(), b["fwd"].abs()
    b["negocios_fwd"] = b["n_trades"].groupby(trading_segments(b.index)).shift(-1)
    b = add_lags(add_lags(b, "ret", 2), "abs_ret", 2)
    b["log_vol"] = np.log(b["volume"])
    b["minuto"] = (b.index.hour - 9) * 60 + b.index.minute
    return b.dropna(subset=FEATURES + ["fwd"])


def carregar(processed_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Conjunto de modelagem de cada ativo, a partir das barras de 1 minuto do pipeline."""
    return {r: montar(g.drop(columns="root")) for r, g in load("bars_1min", processed_dir).groupby("root")}


# Faixas de horário (horas): a 1ª, de 09:00 a 09:30, é a referência das dummies faixa_1 a faixa_6
FAIXAS = [9, 9.5, 10, 12, 14, 16, 17.5, 18 + 35 / 60]
NOMES_FAIXAS = ["09:00-09:30", "09:30-10:00", "10:00-12:00", "12:00-14:00", "14:00-16:00", "16:00-17:30", "17:30-fim"]

# Features candidatas do cap. 6 em diante, por grupo. Todas são conhecidas no fechamento do minuto t;
# as médias e somas móveis e as medidas "do dia" só usam o próprio pregão.
GRUPOS = {
    "retorno com sinal": ["ret", "ret_l1", "ret_l2", "soma_ret_5", "soma_ret_15", "soma_ret_30", "ret_dia", "dist_vwap"],
    "fluxo": ["imbalance", "imbalance_l1", "imbalance_l2", "imbalance_5", "imbalance_sem_diretos", "frac_direto"],
    "intensidade": ["abs_ret", "abs_ret_l1", "abs_ret_l2", "media_5", "media_15", "media_30", "media_60", "media_dia",
                    "amplitude", "amplitude_l1", "amplitude_l2", "abs_imbalance"],
    "atividade": ["log_vol", "log_vol_l1", "log_vol_l2", "log_negocios"],
    "outro ativo": ["ret_outro", "ret_outro_l1", "ret_outro_l2", "imbalance_outro", "abs_ret_outro", "abs_ret_outro_l1",
                    "media_5_outro", "media_30_outro"],
    "horário": ["minuto"] + [f"faixa_{f}" for f in range(1, len(NOMES_FAIXAS))],
}
CANDIDATAS = [c for cols in GRUPOS.values() for c in cols]
# Médias da amplitude no pregão: com a amplitude, formam o "HAR da amplitude" do cap. 6 (seção 9);
# minuto_ny é o horário no relógio de Nova York (cap. 7, seção 9)
EXTRAS = ["amp_media_5", "amp_media_30", "minuto_ny"]
HAR_AMP = ["amplitude", "amp_media_5", "amp_media_30"]
# Horizontes (minutos) do alvo de volatilidade realizada vol_fwd_h (cap. 6, seção 11)
HORIZONTES = [5, 15, 30]


def minutos_desde_abertura_ny(indice: pd.DatetimeIndex) -> np.ndarray:
    """Minutos desde as 9h30 de Nova York (abertura da bolsa de ações americana), para horários de
    Brasília sem fuso. Acompanha o horário de verão dos EUA: a abertura cai às 10h30 de Brasília com
    os EUA no horário de verão e às 11h30 fora dele. Negativo antes da abertura."""
    ny = indice.tz_localize("America/Sao_Paulo").tz_convert("America/New_York")
    return np.asarray((ny.hour - 9) * 60 + ny.minute - 30)


def _movel(s: pd.Series, k: int, func: str = "mean") -> pd.Series:
    # média (ou soma) dos últimos k valores do mesmo pregão, incluindo o atual (no início do dia, dos que houver)
    return s.groupby(s.index.normalize()).transform(lambda x: getattr(x.rolling(k, min_periods=1), func)())


def montar_ampliado(barras: pd.DataFrame, barras_outro: pd.DataFrame) -> pd.DataFrame:
    """As linhas e colunas de montar(barras), mais as features de CANDIDATAS.
    `barras_outro` são as barras de 1 minuto do outro ativo (WIN para o WDO e vice-versa)."""
    d = montar(barras)
    b = barras.copy()
    dia_b = b.index.normalize()
    # alvo: volatilidade realizada dos próximos h minutos, raiz da média dos retornos ao quadrado (bps),
    # sem atravessar a noite nem pausas; vazio quando faltam minutos no trecho. Com h = 1, é o abs_fwd.
    r2_seguinte = ((b["ret"] * 1e4) ** 2).groupby(trading_segments(b.index)).shift(-1)
    seg = trading_segments(b.index)
    for h in HORIZONTES:
        soma = r2_seguinte.groupby(seg).transform(lambda x, h=h: x[::-1].rolling(h, min_periods=h).sum()[::-1])
        d[f"vol_fwd_{h}"] = np.sqrt(soma / h).reindex(d.index)
    b["amplitude"] = (b["high"] - b["low"]) / b["close"] * 1e4            # máxima − mínima do minuto, em bps
    b["log_vol"] = np.log(b["volume"])
    b = add_lags(add_lags(add_lags(b, "amplitude", 2), "log_vol", 2), "imbalance", 2)
    for c in ["amplitude", "amplitude_l1", "amplitude_l2", "log_vol_l1", "log_vol_l2", "imbalance_l1", "imbalance_l2"]:
        d[c] = b[c].reindex(d.index)
    # retorno desde a abertura do pregão e distância ao VWAP acumulado do dia, em bps
    abertura = b["open"].groupby(dia_b).transform("first")
    vwap_dia = (b["vwap"] * b["volume"]).groupby(dia_b).cumsum() / b["volume"].groupby(dia_b).cumsum()
    d["ret_dia"] = np.log(d["close"] / abertura.reindex(d.index)) * 1e4
    d["dist_vwap"] = (d["close"] / vwap_dia.reindex(d.index) - 1) * 1e4
    # médias e somas móveis nas linhas do conjunto de modelagem, dentro do pregão (como o HAR do cap. 4)
    for k in [5, 15, 30, 60]:
        d[f"media_{k}"] = _movel(d["abs_ret"], k)
    d["amp_media_5"], d["amp_media_30"] = _movel(d["amplitude"], 5), _movel(d["amplitude"], 30)
    for k in [5, 15, 30]:
        d[f"soma_ret_{k}"] = _movel(d["ret"], k, "sum")
    d["media_dia"] = d["abs_ret"].groupby(d.index.normalize()).transform(lambda x: x.expanding().mean())
    d["imbalance_5"] = _movel(d["imbalance"], 5)
    d["abs_imbalance"] = d["imbalance"].abs()
    d["frac_direto"] = d["volume_direto"] / d["volume"]
    d["log_negocios"] = np.log(d["n_trades"])
    faixa = pd.cut(d.index.hour + d.index.minute / 60, FAIXAS, right=False, labels=False)
    for f in range(1, len(NOMES_FAIXAS)):
        d[f"faixa_{f}"] = (faixa == f).astype(float)
    d["minuto_ny"] = minutos_desde_abertura_ny(d.index)
    # outro ativo no mesmo minuto t (o fechamento dos dois é simultâneo)
    o = barras_outro.copy()
    o["ret"] = o["ret"] * 1e4
    o["abs_ret"] = o["ret"].abs()
    o = add_lags(add_lags(o, "ret", 2), "abs_ret", 1)
    o["media_5"], o["media_30"] = _movel(o["abs_ret"], 5), _movel(o["abs_ret"], 30)
    mapa = {"ret": "ret_outro", "ret_l1": "ret_outro_l1", "ret_l2": "ret_outro_l2", "imbalance": "imbalance_outro",
            "abs_ret": "abs_ret_outro", "abs_ret_l1": "abs_ret_outro_l1", "media_5": "media_5_outro", "media_30": "media_30_outro"}
    o = o[list(mapa)].rename(columns=mapa).reindex(d.index)
    # minuto sem negócio no outro ativo (ou começo de trecho): sem movimento nem fluxo; médias seguem a última do dia
    medias = ["media_5_outro", "media_30_outro"]
    o[medias] = o[medias].groupby(o.index.normalize()).ffill()
    d[list(mapa.values())] = o.fillna(0.0)
    return d


def carregar_ampliado(processed_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Conjunto de modelagem com as features de CANDIDATAS, nas mesmas linhas de carregar()."""
    barras = {r: g.drop(columns="root") for r, g in load("bars_1min", processed_dir).groupby("root")}
    return {r: montar_ampliado(barras[r], barras["WIN" if r == "WDO" else "WDO"]) for r in barras}


def dividir(dados: dict[str, pd.DataFrame], frac_treino: float = 0.7):
    """Divide por data, nunca por sorteio: os primeiros `frac_treino` dos pregões vão para o treino
    e o restante para o teste. Devolve (treino, teste), dicionários por ativo."""
    dias = sorted(set().union(*(d.index.normalize().unique() for d in dados.values())))
    corte = dias[round(frac_treino * len(dias))]
    treino = {r: d[d.index < corte] for r, d in dados.items()}
    teste = {r: d[d.index >= corte] for r, d in dados.items()}
    return treino, teste

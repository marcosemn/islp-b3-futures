"""Análise de sobrevivência nas barras de 1 minuto (cap. 11).

`tempo_ate_toque` mede, a partir do fechamento de cada minuto, quanto tempo o preço leva para andar
uma distância para cima ou para baixo, com censura no fim do trecho de negociação.
`sobrevivencia_browniano` dá a curva de sobrevivência desse tempo quando o preço é um movimento
browniano com volatilidade conhecida. `logrank_e_escore` calcula o teste log-rank e o teste de
escore do modelo de Cox com um preditor binário, para comparar os dois."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.features import trading_segments


def tempo_ate_toque(barras: pd.DataFrame, distancia: float) -> pd.DataFrame:
    """Para cada barra t: minutos até a máxima ou a mínima de uma barra seguinte do mesmo trecho de
    negociação chegar a close_t + distancia ou close_t − distancia (na unidade do preço, em pontos).

    Devolve, no índice das barras:
    - tempo: minutos até o fim da barra do toque; sem toque, minutos até o fim do trecho;
    - evento: True se o preço tocou uma das duas distâncias dentro do trecho;
    - censura: minutos do fim da barra t ao fim da última barra do trecho (0 na última barra, que
      não tem futuro e deve ficar de fora).
    O tempo é de relógio: minutos sem negócio (sem barra) também contam. O trecho termina no fim do
    pregão ou numa pausa (`trading_segments`), e é aí que a observação é censurada."""
    seg = trading_segments(barras.index)
    n = len(barras)
    tempo, censura = np.full(n, np.nan), np.full(n, np.nan)
    evento = np.zeros(n, bool)
    minuto = (barras.index - barras.index.normalize()).total_seconds().to_numpy() / 60
    fech, maxi, mini = (barras[c].to_numpy(float) for c in ["close", "high", "low"])
    for s in np.unique(seg):
        ix = np.flatnonzero(seg == s)
        m = len(ix)
        t = minuto[ix]
        censura[ix] = t[-1] - t
        tempo[ix] = censura[ix]
        if m < 2:
            continue
        # toque[i, j]: a barra j, posterior a i, chega a uma das duas distâncias a partir do fechamento de i
        toque = (maxi[ix][None, :] >= fech[ix][:, None] + distancia) | (mini[ix][None, :] <= fech[ix][:, None] - distancia)
        toque &= np.triu(np.ones((m, m), bool), 1)
        tocou = toque.any(1)
        primeiro = toque.argmax(1)
        tempo[ix] = np.where(tocou, t[primeiro] - t, censura[ix])
        evento[ix] = tocou
    return pd.DataFrame({"tempo": tempo, "evento": evento, "censura": censura}, index=barras.index)


def sobrevivencia_browniano(t, sigma, distancia):
    """P(T > t) para o primeiro instante T em que um movimento browniano sem tendência, partindo de 0,
    com volatilidade `sigma` por raiz de minuto, chega a +distancia ou −distancia (sigma e distancia
    na mesma unidade, por exemplo bps). Com u = t·sigma²/distancia², P(T > t) = P(T₁ > u), em que T₁ é
    o tempo do browniano padrão para sair de (−1, 1): o tempo escala com (distancia/sigma)².

    Para u < 1, usa a soma de imagens, P(T₁ > u) = Σ_k (−1)^k [Φ((2k+1)/√u) − Φ((2k−1)/√u)];
    para u ≥ 1, a série de Fourier, P(T₁ > u) = (4/π) Σ_n (−1)^n/(2n+1) exp(−(2n+1)²π²u/8).
    As duas são exatas; cada uma converge rápido na sua faixa. E[T] = distancia²/sigma²."""
    t, sigma, distancia = np.broadcast_arrays(*(np.asarray(x, float) for x in (t, sigma, distancia)))
    u = (t * sigma**2 / distancia**2).ravel()
    out = np.ones_like(u)
    curto, longo = (u > 0) & (u < 1), u >= 1
    if curto.any():
        k = np.arange(-15, 16)[:, None]
        r = np.sqrt(u[curto])
        out[curto] = np.sum((-1.0) ** np.abs(k) * (norm.cdf((2 * k + 1) / r) - norm.cdf((2 * k - 1) / r)), 0)
    if longo.any():
        n = np.arange(30)[:, None]
        out[longo] = 4 / np.pi * np.sum((-1.0) ** n / (2 * n + 1) * np.exp(-((2 * n + 1) ** 2) * np.pi**2 * u[longo] / 8), 0)
    return np.clip(out, 0.0, 1.0).reshape(t.shape)


def logrank_e_escore(tempo, evento, grupo) -> dict:
    """Teste log-rank do grupo 1 contra o grupo 0 e teste de escore do modelo de Cox com o grupo como
    único preditor, em β = 0, com a aproximação de Breslow para empates.

    Os dois somam, em cada tempo de evento d_k, o observado menos o esperado no grupo 1,
    q_1k − q_k·r_1k/r_k (o numerador é o mesmo). Muda a variância de cada termo: a do log-rank é a
    hipergeométrica, q_k·p_k(1 − p_k)·(r_k − q_k)/(r_k − 1), com p_k = r_1k/r_k; a do escore de Cox com
    Breslow não tem o fator (r_k − q_k)/(r_k − 1), que só difere de 1 quando há empates (q_k > 1).
    Devolve o numerador e as duas estatísticas qui-quadrado (1 grau de liberdade)."""
    tempo, evento, grupo = np.asarray(tempo, float), np.asarray(evento, bool), np.asarray(grupo, bool)
    tempos = np.unique(tempo[evento])
    # em risco logo antes de cada tempo de evento: quem tem tempo >= d_k
    ordem = np.sort(tempo)
    ordem1 = np.sort(tempo[grupo])
    r = len(tempo) - np.searchsorted(ordem, tempos, side="left")
    r1 = len(ordem1) - np.searchsorted(ordem1, tempos, side="left")
    q = np.bincount(np.searchsorted(tempos, tempo[evento]), minlength=len(tempos))
    q1 = np.bincount(np.searchsorted(tempos, tempo[evento & grupo]), minlength=len(tempos))
    p = r1 / r
    u = np.sum(q1 - q * p)
    var_breslow = np.sum(q * p * (1 - p))
    fator = np.where(r > 1, (r - q) / np.maximum(r - 1, 1), 1.0)
    var_logrank = np.sum(q * p * (1 - p) * fator)
    return {"observado_menos_esperado": u, "qui2_logrank": u**2 / var_logrank, "qui2_escore_cox": u**2 / var_breslow}

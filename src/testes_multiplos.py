"""Testes múltiplos (cap. 13).

`grade` põe uma série de minutos numa matriz pregões × minutos do dia: a base das regras de direção, em que
o sinal de cada minuto e os retornos seguintes ficam alinhados pelo horário.
`estatisticas_pareadas` calcula o t das médias diárias e o t dos minutos de muitas regras de uma vez, para
qualquer pareamento entre os pregões dos sinais e os dos retornos: a identidade dá os testes nos próprios
dados, e as permutações dão o placebo e a distribuição nula por pregões.
`rejeitar` e `p_ajustados` aplicam Bonferroni, Holm e Benjamini-Hochberg (algoritmos 13.1 a 13.3 do livro),
vetorizados nas linhas, para muitas famílias de testes de uma vez.
`max_t_degraus` controla a FWER com a distribuição conjunta reamostrada das estatísticas (Westfall e Young,
1993; Romano e Wolf, 2005), que leva em conta a correlação entre os testes.
`fdr_reamostragem` é o algoritmo 13.4 do livro: a FDR estimada de cada corte com a distribuição nula reamostrada."""

from __future__ import annotations

import numpy as np
import pandas as pd


def grade(serie: pd.Series, dias, n_min: int = 570, inicio: str = "09:00") -> np.ndarray:
    """Matriz pregões × minutos desde `inicio` (0 a n_min − 1), com o valor da série em cada minuto e zero
    onde ela não tem valor (minuto sem linha, valor vazio, pregão fora de `dias`). `dias` são as datas
    (meia-noite) das linhas, na ordem desejada."""
    pos = pd.Index(dias).get_indexer(serie.index.normalize())
    h0, m0 = (int(x) for x in inicio.split(":"))
    u = np.asarray((serie.index.hour - h0) * 60 + serie.index.minute - m0)
    ok = (pos >= 0) & (u >= 0) & (u < n_min)
    g = np.zeros((len(dias), n_min))
    g[pos[ok], u[ok]] = np.nan_to_num(serie.to_numpy(float)[ok])
    return g


def estatisticas_pareadas(C, Q, N, perm):
    """Estatísticas t de m regras para B pareamentos entre pregões.

    C, Q e N são m × n × n, com o pregão do sinal na 1ª dimensão e o dos retornos na 2ª: a soma dos produtos
    sinal × retorno seguinte, a soma dos quadrados desses produtos e o número de minutos em comum. `perm`
    (B × n) diz, para cada pregão dos retornos, de que pregão vem o sinal; a identidade dá os testes nos dados.

    Devolve (t_pregoes, t_minutos), cada um B × m: o t da média dos n resultados diários (n − 1 graus de
    liberdade) e o t da média de todos os minutos, como se fossem independentes."""
    perm = np.atleast_2d(perm)
    d = np.arange(perm.shape[1])
    P = C[:, perm, d]                                    # m × B × n: o resultado de cada pregão
    t_preg = P.mean(2) / (P.std(2, ddof=1) / np.sqrt(perm.shape[1]))
    s, q, n = P.sum(2), Q[:, perm, d].sum(2), N[:, perm, d].sum(2)
    media = s / n
    t_min = media / np.sqrt((q - n * media ** 2) / (n - 1) / n)
    return t_preg.T, t_min.T


def _ordem(p):
    p = np.atleast_2d(np.asarray(p, float))
    o = np.argsort(p, axis=-1, kind="stable")
    return p, o, np.take_along_axis(p, o, -1)


def _desordenar(valores_ordenados, o):
    out = np.empty_like(valores_ordenados)
    np.put_along_axis(out, o, valores_ordenados, -1)
    return out


def rejeitar(p, nivel: float = 0.05, metodo: str = "holm"):
    """Decisões de uma família de m testes (a última dimensão de `p`; as outras são famílias independentes).

    - "nenhum": p ≤ nivel;
    - "bonferroni": p ≤ nivel / m;
    - "holm": em ordem crescente, rejeita enquanto p_(j) ≤ nivel / (m + 1 − j), e para no primeiro que falha;
    - "bh" (Benjamini-Hochberg): acha o maior j com p_(j) ≤ nivel · j / m e rejeita os j menores.
    Os empates no corte contam como rejeição, como no `multipletests` do statsmodels."""
    um = np.ndim(p) == 1
    p, o, ps = _ordem(p)
    m = p.shape[-1]
    j = np.arange(1, m + 1)
    if metodo == "nenhum":
        rej = p <= nivel
    elif metodo == "bonferroni":
        rej = p <= nivel / m
    elif metodo == "holm":
        rej = _desordenar(np.cumprod(ps <= nivel / (m + 1 - j), -1).astype(bool), o)
    elif metodo == "bh":
        passa = ps <= nivel * j / m
        rej = _desordenar(np.flip(np.maximum.accumulate(np.flip(passa, -1), -1), -1), o)
    else:
        raise ValueError(metodo)
    return rej[0] if um else rej


def p_ajustados(p, metodo: str = "holm"):
    """P-valores ajustados (o menor nível em que cada hipótese seria rejeitada), na última dimensão:
    Bonferroni, min(1, m·p); Holm, o máximo acumulado de (m + 1 − j)·p_(j); Benjamini-Hochberg, o mínimo,
    da posição j até o fim, de m·p_(i)/i (o q-valor do laboratório do livro)."""
    um = np.ndim(p) == 1
    p, o, ps = _ordem(p)
    m = p.shape[-1]
    j = np.arange(1, m + 1)
    if metodo == "bonferroni":
        aj = np.minimum(1, m * p)
    elif metodo == "holm":
        aj = _desordenar(np.minimum(1, np.maximum.accumulate((m + 1 - j) * ps, -1)), o)
    elif metodo == "bh":
        aj = _desordenar(np.minimum(1, np.flip(np.minimum.accumulate(np.flip(m * ps / j, -1), -1), -1)), o)
    else:
        raise ValueError(metodo)
    return aj[0] if um else aj


def max_t_degraus(t, t_nulo):
    """P-valores ajustados pela FWER com o máximo de |t| reamostrado, em degraus (*step-down*).

    `t` (m) são as estatísticas nos dados; `t_nulo` (B × m), as mesmas estatísticas em B reamostras feitas
    sob a hipótese nula, com a mesma reamostra para todos os testes (o que preserva a correlação entre eles).
    Em ordem decrescente de |t|, o p-valor de cada hipótese é a fração das reamostras em que o máximo de |t*|
    entre ela e as hipóteses abaixo dela chega ao |t| observado, (1 + contagem) / (B + 1); depois, o máximo
    acumulado garante a ordem. A primeira hipótese usa o máximo entre todas: é o p-valor de uma etapa só."""
    a, an = np.abs(np.asarray(t, float)), np.abs(np.asarray(t_nulo, float))
    o = np.argsort(-a, kind="stable")
    restante = np.flip(np.maximum.accumulate(np.flip(an[:, o], 1), 1), 1)   # B × m: máximo entre o[k:]
    p = np.maximum.accumulate((1 + (restante >= a[o]).sum(0)) / (an.shape[0] + 1))
    out = np.empty_like(p)
    out[o] = p
    return out


def fdr_reamostragem(t, t_nulo, q: float):
    """Algoritmo 13.4 do livro: para cada corte c (cada |t| observado), R = número de |t_j| ≥ c e
    V̂ = média, nas B reamostras nulas, do número de |t*_j| ≥ c; a FDR estimada é V̂ / R.
    Devolve o menor corte com FDR estimada ≤ q (o de mais rejeições) e a tabela de todos os cortes."""
    a = np.sort(np.abs(np.asarray(t, float)))[::-1]
    an = np.sort(np.abs(np.asarray(t_nulo, float)).ravel())
    R = np.arange(1, len(a) + 1)
    V = (an.size - np.searchsorted(an, a, side="left")) / np.asarray(t_nulo).shape[0]
    tab = pd.DataFrame({"corte": a, "R": R, "V": V, "FDR": V / R})
    ok = tab[tab["FDR"] <= q]
    escolha = ok.iloc[-1] if len(ok) else None
    return escolha, tab

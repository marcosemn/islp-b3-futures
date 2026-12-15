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
`fdr_reamostragem` é o algoritmo 13.4 do livro: a FDR estimada de cada corte com a distribuição nula reamostrada.
`reality_check_spa` pergunta se a melhor de muitas estratégias bate um referencial (White, 2000; Hansen, 2005).
`tweedie_nucleo` e `mistura_dois_grupos` estimam o efeito verdadeiro de cada teste descontando a seleção
(bayes empírico; Efron, 2011), e `sharpe_deflacionado` desconta do Sharpe da melhor estratégia o maior Sharpe
esperado só por sorte (Bailey e López de Prado, 2014)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats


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


def reality_check_spa(d, contagens):
    """A melhor de k estratégias bate o referencial? Reality check de White (2000) e SPA de Hansen (2005).

    `d` (k × n): o resultado de cada estratégia menos o do referencial em n períodos (aqui, o resultado de cada
    pregão contra não operar). `contagens` (B × n): quantas vezes cada período entra em cada reamostra
    bootstrap (sorteio de períodos inteiros, com reposição). H0: nenhuma estratégia tem média positiva.

    Devolve a estratégia de maior t ("melhor"), o seu t e os p-valores (1 + contagem) / (B + 1):
    - "white": o máximo de √n·média, sem padronizar, com as médias de todas as estratégias recentradas em zero;
    - "spa_superior": o mesmo com o t (padronizado), também com todas recentradas;
    - "spa_consistente": a versão que Hansen recomenda: as estratégias muito ruins (t abaixo de −√(2·log log n))
      ficam com a própria média negativa e quase não entram no máximo;
    - "spa_inferior": só as estratégias de média positiva são recentradas.
    As três versões do SPA ficam em ordem: inferior ≤ consistente ≤ superior. "nulo" traz as B estatísticas
    reamostradas da versão consistente."""
    d = np.asarray(d, float)
    contagens = np.asarray(contagens)
    n, B = d.shape[1], contagens.shape[0]
    m, w = d.mean(1), d.std(1, ddof=1)
    mb = contagens @ d.T / n                                   # B × k: as médias de cada reamostra
    t = np.sqrt(n) * m / w
    out = {"melhor": int(np.argmax(t)), "t": float(t.max())}
    v, vb = np.sqrt(n) * m.max(), np.sqrt(n) * (mb - m).max(1)
    out["white"] = (1 + (vb >= v).sum()) / (B + 1)
    T = max(t.max(), 0.0)
    limite = -np.sqrt(w ** 2 / n * 2 * np.log(np.log(n)))
    for nome, g in [("spa_superior", m), ("spa_consistente", np.where(m >= limite, m, 0.0)),
                    ("spa_inferior", np.maximum(m, 0.0))]:
        tb = np.maximum((np.sqrt(n) * (mb - g) / w).max(1), 0.0)
        out[nome] = (1 + (tb >= T).sum()) / (B + 1)
        if nome == "spa_consistente":
            out["nulo"] = tb
    return out


def tweedie_nucleo(z, sigma0: float = 1.0, em=None):
    """E[μ | z] pela fórmula de Tweedie, com z = μ + ruído N(0, σ0²): z + σ0²·(log f)'(z), em que f, a densidade
    de todos os z, é estimada por núcleo gaussiano (banda de Scott). Não supõe nada sobre a distribuição dos μ.
    Avalia nos pontos `em` (padrão: os próprios z)."""
    z = np.asarray(z, float)
    x = z if em is None else np.asarray(em, float)
    f = stats.gaussian_kde(z)
    h = 1e-4
    return x + sigma0 ** 2 * (np.log(f(x + h)) - np.log(f(x - h))) / (2 * h)


def mistura_dois_grupos(z, sigma0: float = 1.0, em=None):
    """Bayes empírico com dois grupos: uma fração π0 dos testes não tem efeito (μ = 0), e o resto tem μ ~ N(0, τ²);
    então z ~ π0·N(0, σ0²) + (1 − π0)·N(0, σ0² + τ²). Ajusta π0 e τ por máxima verossimilhança e devolve
    (π0, τ, E[μ | z]), com E[μ | z] = P(com efeito | z) · τ²/(σ0² + τ²) · z, nos pontos `em` (padrão: os próprios z).
    É a fórmula de Tweedie com a densidade dos z dada pela mistura ajustada."""
    z = np.asarray(z, float)

    def dens(par, x):
        p0, tau = 1 / (1 + np.exp(-par[0])), np.exp(par[1])
        f0 = stats.norm.pdf(x, 0, sigma0)
        f1 = stats.norm.pdf(x, 0, np.sqrt(sigma0 ** 2 + tau ** 2))
        return p0, tau, f1, p0 * f0 + (1 - p0) * f1

    r = optimize.minimize(lambda par: -np.log(dens(par, z)[3]).sum(), x0=[1.0, 0.0], method="Nelder-Mead",
                          options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
    x = z if em is None else np.asarray(em, float)
    p0, tau, f1, f = dens(r.x, x)
    return p0, tau, (1 - p0) * f1 / f * tau ** 2 / (sigma0 ** 2 + tau ** 2) * x


def sharpe_deflacionado(sr, n, n_testes, var_sr, assimetria=0.0, curtose=3.0):
    """Sharpe deflacionado (Bailey e López de Prado, 2014).

    `sr`: o Sharpe por período da estratégia escolhida; `n`: o número de períodos; `n_testes`: o número de testes
    independentes de onde ela saiu; `var_sr`: a variância dos Sharpe entre as estratégias testadas; `assimetria` e
    `curtose` (não o excesso) dos resultados da escolhida. Devolve (sr0, dsr): sr0 é o maior Sharpe esperado só por
    sorte entre `n_testes` (pela aproximação do máximo de normais), e dsr, a probabilidade de o Sharpe verdadeiro
    passar de sr0, com o erro-padrão do Sharpe corrigido pela assimetria e pela curtose."""
    g = np.euler_gamma
    sr0 = np.sqrt(var_sr) * ((1 - g) * stats.norm.ppf(1 - 1 / n_testes) + g * stats.norm.ppf(1 - 1 / (n_testes * np.e)))
    dsr = stats.norm.cdf((sr - sr0) * np.sqrt(n - 1) / np.sqrt(1 - assimetria * sr + (curtose - 1) / 4 * sr ** 2))
    return sr0, dsr

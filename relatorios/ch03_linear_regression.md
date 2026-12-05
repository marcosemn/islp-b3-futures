# Cap. 3: Regressão linear aplicada a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Inferência no treino (20/10 a 19/11, 22 pregões); previsão fora da amostra no teste (23/11 a 04/12, 10 pregões). **Versão:** 05/12/2026. **Detalhamento e código:** [notebook do cap. 3](../notebooks/ch03_linear_regression.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#regressão-linear-islp-cap-3).

---

## Perguntas respondidas

**1. O \|retorno\| de um minuto tem efeito estatisticamente significativo sobre o \|retorno\| do minuto seguinte?**
Sim. Cada bp de \|retorno\| atual acrescenta, em média, 0,30 bp (WDO) e 0,34 bp (WIN) ao minuto seguinte, com estatística t de 15 a 16 com erros-padrão HAC e de 5,9 com bootstrap por pregões ([cap. 5](ch05_resampling.md)). Mas sozinho ele explica só 9% a 12% da variância ([A1](#a1-o-efeito-do-retorno-atual)).

**2. Alguma combinação das 9 features explica a direção do próximo minuto?**
Não, na prática. O teste F de todas as features tem p-valor de 0,19 (WDO) e 0,040 (WIN), nenhum coeficiente passa na correção para testes múltiplos e o R² fora da amostra fica entre −0,4% e +0,1%, com e sem os negócios diretos ([A6](#a6-direção-do-próximo-minuto)).

**3. As premissas clássicas da regressão valem para estes dados?**
Não. Há heterocedasticidade forte, outliers de 5 a 6 vezes a frequência de uma normal e 26/10 concentrando 56% (WDO) e 75% (WIN) dos minutos mais influentes. A autocorrelação dos erros é a exceção: é desprezível ([A5](#a5-diagnóstico-do-modelo)).

---

## Premissas

1. **Os mesmos dados do cap. 2.** As 9 features e os dois alvos (direção e intensidade do próximo minuto, em bps) vêm de `src/dataset.py`, com a mesma divisão por data.
2. **Toda a inferência usa só o treino.** Coeficientes, testes e escolhas de especificação são feitos nos 22 primeiros pregões. O teste mede a previsão fora da amostra e nunca é usado para escolher o modelo.
3. **Erros-padrão HAC (Newey-West) em todos os testes**, com 5 defasagens. *Testado:* o erro-padrão comum aparece ao lado quando a diferença importa; na regressão simples, o HAC é 2,3 a 2,6 vezes maior. O HAC com 5 defasagens não captura a dependência que dura o pregão inteiro: o bootstrap por pregões dá um erro-padrão 2,6 vezes o HAC ([cap. 5](ch05_resampling.md)).
4. **O horário entra como faixas** (7 faixas, com a primeira meia hora como referência), e o dia 26/10, que está no treino, tem uma *dummy* própria.
5. **O volume é centralizado na média do treino** nos termos de interação, para que os coeficientes sejam lidos num minuto de volume médio.
6. **O KNN da comparação final usa o K escolhido no cap. 2**, que foi escolhido olhando o teste. Isso favorece o KNN.
7. **A intensidade (\|retorno\|) não é transformada**, apesar da heterocedasticidade. O log, sugerido pelo livro, esbarra nos minutos de \|retorno\| zero, frequentes no WDO; a inferência usa erros-padrão robustos.

---

## Achados

### A1. O efeito do \|retorno\| atual
- **O efeito é medido com precisão:** 0,30 bp (WDO) e 0,34 bp (WIN) a mais no \|retorno\| seguinte por bp de \|retorno\| atual. O intervalo de confiança de 95% com erros HAC é de [0,26; 0,34] no WDO e [0,30; 0,39] no WIN.
- **O erro-padrão robusto é mais que o dobro do comum** (no WDO, 0,020 contra 0,009), mas a estatística t continua entre 15 e 16. Sorteando pregões inteiros no bootstrap, o erro-padrão do WDO é 0,050, 2,6 vezes o HAC, e t cai para 5,9 ([cap. 5](ch05_resampling.md)).
- **Significativo não é o mesmo que forte.** O R² é de 8,8% (WDO) e 11,8% (WIN), e o erro típico da reta (RSE) é de 2,6 e 4,1 bps, do tamanho do próprio \|retorno\| típico.
- **O modelo fala da média, não de um minuto.** Num minuto de 5 bps no WDO, a média do minuto seguinte está entre 3,1 e 3,4 bps, mas o intervalo de previsão para um minuto específico vai de −1,9 a 8,3 bps. O limite negativo, impossível para um \|retorno\|, mostra que a premissa de erros normais não vale.

![Reta ajustada, intervalo de confiança da média e intervalo de previsão](../figures/ch03_simples.png)

### A2. Regressão múltipla e teste F
- **O conjunto das 9 features explica a intensidade:** F = 122 (WDO) e 154 (WIN), p-valor ≈ 0.
- **As defasagens de \|retorno\| acrescentam informação** além do minuto atual (p-valor ≈ 0); volume e horário, juntos, também.
- **As features de direção quase não acrescentam:** retornos com sinal e desequilíbrio de agressão, juntos, têm p-valor de 0,18 (WDO) e 0,054 (WIN).
- **Com as features juntas, cada coeficiente de \|retorno\| cai à metade ou menos** (no WDO, o atual vai de 0,30 para 0,15), porque sozinho ele carrega o efeito das defasagens e do horário.

### A3. Confusão: o volume do WIN
- **Sozinho, o volume parece importar; com as outras features, não.** No WIN, o coeficiente do log do volume é +1,19 (p-valor ≈ 0) na regressão simples e −0,15 (p-valor 0,15) na múltipla. O volume alto aparece junto com minutos agitados (correlação de 0,39) e com a manhã (−0,61 com o horário) e "empresta" o efeito dessas variáveis. É o exemplo do jornal no livro.
- **Não é colinearidade:** o VIF fica entre 1,0 e 1,8 em todas as features, longe do limite de 5 a 10.
- **No WDO, o volume continua importando** na múltipla (0,30, p-valor ≈ 0), embora bem menos que sozinho (0,90).

### A4. Horário, interações e não linearidade
- **O horário tem formato próprio em cada ativo.** As faixas, juntas, são significativas (F = 19,3 no WDO e 24,7 no WIN). No WDO, a agitação cai a partir das 12h (−0,5 a −0,8 bp em relação à primeira meia hora). No WIN, a faixa das 10h às 12h é mais agitada que a abertura (+1,1 bp), o mesmo formato do volume.
- **O dia 26/10 foi mais agitado do que o \|retorno\| de cada minuto indica:** +2,1 bps no WDO e +4,9 bps no WIN.
- **A interação \|retorno\| × volume tem sinais opostos:** +0,067 no WDO (p-valor 0,0002) e −0,068 no WIN (p-valor 0,014).
- **A relação acelera nos extremos nos dois ativos:** o termo quadrático é positivo e significativo (p-valor 0,001 no WDO e 0,0004 no WIN). Isso confirma, com outro método, que a curva real não achata (cap. 2). No WDO, ele só passou a ser significativo com 32 pregões, quando 19/11, com o maior movimento do WDO, entrou no treino.
- **Significativo no treino não garante previsão melhor.** O R² fora da amostra cai quando entra a interação, significativa no treino: de 13,6% para 13,5% no WDO e de 12,2% para 11,6% no WIN. Já o R² do treino sobe sempre que se acrescenta um termo.

### A5. Diagnóstico do modelo
- **Heterocedasticidade forte:** o tamanho do resíduo cresce com o valor ajustado (correlação de 0,40 no WDO e 0,46 no WIN), e o teste de Breusch-Pagan tem p-valor ≈ 0. É o principal motivo de o erro-padrão robusto sair mais que o dobro do comum.
- **Autocorrelação dos erros desprezível:** Durbin-Watson de 2,0 e autocorrelação de lag 1 de −0,01 nos dois ativos.
- **Sem não linearidade restante:** o resíduo médio fica perto de zero em toda a faixa de valores ajustados.
- **Outliers e influência:** 1,5% dos minutos têm resíduo estudentizado acima de 3 em valor absoluto, nos dois ativos, de 5 a 6 vezes o esperado numa normal. Entre os minutos mais influentes (1% do treino), 70 de 124 (WDO) e 92 de 123 (WIN) são de 26/10; no WDO, outros 19 são de 19/11. Sem eles, o coeficiente linear do \|retorno\| no WIN cai de 0,063 para 0,011, e o R² do treino de 24,4% para 20,7%.

![Resíduos contra valores ajustados](../figures/ch03_residuos.png)

### A6. Direção do próximo minuto
- **O conjunto quase não explica a direção.** O teste F tem p-valor de 0,19 (WDO) e 0,040 (WIN); sem os negócios diretos, 0,17 e 0,050. No WIN, ele fica no limite de 5%, puxado por `abs_ret` e `log_vol`.
- **Fora da amostra, o R² fica em torno de zero:** +0,14% no WDO, compatível com a reversão de 1 minuto do notebook 00 e pequeno demais para uso, e −0,42% no WIN.
- **Alguns coeficientes isolados têm p-valor abaixo de 0,05**, mas nenhum passa no critério de Bonferroni (0,05/9 ≈ 0,0056). Com 9 coeficientes por modelo, o acaso produz em média 0,45 resultado assim.

### A7. Regressão linear × KNN fora da amostra
- **No WDO, a regressão linear vence o KNN:** as três especificações lineares ficam entre 13,6% e 14,2% de R² fora da amostra, contra 12,3% do KNN. A melhor é a mais simples, com as 9 features do cap. 2.
- **No WIN, a especificação completa fica à frente:** 12,9%, contra 12,3% do KNN e 12,2% com só as faixas de horário; a linear com 9 features fica atrás (9,7%). O K do KNN foi escolhido olhando o teste, e apontar a melhor das especificações lineares também seria.
- **As faixas de horário ajudaram só no WIN** (de 9,7% para 12,2%). No WDO, a reta em `minuto` funcionou melhor fora da amostra (14,2% contra 13,6%).
- **O resultado depende do período de teste.** Com 22 pregões (teste de 11/11 a 19/11), o KNN vencia no WIN (24,2% contra 20,9%) e o linear completo era o melhor no WDO; com 27, empatavam no WIN.

---

## Apêndice técnico

**Dados.** `src/dataset.py` (`carregar` e `dividir`), os mesmos do cap. 2. No treino, 12.431 minutos de WDO e 12.315 de WIN. O notebook acrescenta as faixas de horário, a dummy de 26/10 e o volume centralizado.

**Modelos e testes.**

| Seção | Método | Implementação |
|---|---|---|
| A1 | Regressão simples, IC e intervalo de previsão | `statsmodels.formula.api.ols`, `get_prediction().summary_frame()` |
| A2, A3 | Regressão múltipla, teste F global e de grupos | `.fit(cov_type="HAC", cov_kwds={"maxlags": 5})`, `.f_test()` sobre a covariância robusta |
| A4 | Dummies, interação e termo quadrático | fórmulas `C(faixa)`, `abs_ret:log_vol_c`, `I(abs_ret ** 2)` |
| A5 | Diagnóstico | `het_breuschpagan`, `durbin_watson`, `OLSInfluence` (resíduo estudentizado, alavancagem, distância de Cook), `variance_inflation_factor` |
| A7 | Comparação com o KNN | `StandardScaler` + `KNeighborsRegressor` com o K do cap. 2 |

As medidas de influência usam o ajuste com erro-padrão comum, porque dependem só dos coeficientes e dos resíduos, que são os mesmos.

**Bibliotecas.** statsmodels 0.15.0, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.5.5, matplotlib 3.11.2.

**Verificações feitas.**
- A centralização do volume não muda o ajuste: os R² com e sem centralizar são idênticos; mudam só os coeficientes de `abs_ret` e do volume.
- O termo quadrático positivo não vem de 26/10, o dia de maior alavancagem: no mesmo modelo sem a dummy, ele vai de 0,0065 para 0,0082 no WDO e de 0,0032 para 0,0068 no WIN quando esse dia sai (p-valor < 0,0001 nos dois; notebook, seção 4).
- As médias por faixa de \|retorno\| (cap. 2, seção 1) e o termo quadrático apontam na mesma direção: a curva real não achata.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

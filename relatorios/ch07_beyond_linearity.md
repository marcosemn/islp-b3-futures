# Cap. 7: Além da linearidade aplicado a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Todas as escolhas usam o treino (20/10 a 19/11, 22 pregões); o teste (23/11 a 04/12, 10 pregões) só confere. **Versão:** 06/12/2026. **Detalhamento e código:** [notebook do cap. 7](../notebooks/ch07_beyond_linearity.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#modelos-não-lineares-islp-cap-7).

---

## Perguntas respondidas

**1. A intensidade do minuto seguinte depende das features de forma curva?**
Do horário, sim; da amplitude, quase nada. A agitação ao longo do dia é curva: o WDO se acalma ao longo do pregão, e o WIN tem um pico entre 10h e 12h; sozinho, o horário explica de 6% a 8% do \|retorno\| do minuto seguinte ([A1](#a1-o-horário-polinômio-e-bandas-de-confiança-notebook-seção-1) e [A2](#a2-o-horário-degraus-e-splines-notebook-seções-2-e-3)). Já o \|retorno\| seguinte cresce quase em linha reta com a amplitude do minuto atual: a melhor curva ganha meio ponto de R² da reta no WDO e nada no WIN ([A3](#a3-a-amplitude-polinômio-splines-spline-suavizada-e-regressão-local-notebook-seções-3-a-5)). Um GAM com a amplitude e o horário não passa o HAR da amplitude linear do cap. 6 no 1 minuto, mas, no WIN, ganha dia a dia e cada vez mais com o horizonte, por causa do horário: +6,9 pontos de R² na volatilidade dos próximos 30 minutos ([A4](#a4-gam-notebook-seção-6) e [A5](#a5-gam-logístico-notebook-seção-7)).

**2. Os procedimentos do livro para escolher e avaliar as curvas funcionam nestes dados?**
Em parte. As bandas de confiança da fórmula clássica ficam quase 4 vezes estreitas demais; o GCV, o atalho do livro para o LOOCV, escolhe curvas flexíveis demais e piora o teste; o teste de não linearidade com erro-padrão clássico acha curvas que somem com HAC. Os polinômios de grau alto explodem nas pontas, como o livro avisa, e as splines naturais resolvem isso. A validação cruzada por blocos de pregões é a recomendada ([A1](#a1-o-horário-polinômio-e-bandas-de-confiança-notebook-seção-1), [A3](#a3-a-amplitude-polinômio-splines-spline-suavizada-e-regressão-local-notebook-seções-3-a-5) e [A4](#a4-gam-notebook-seção-6)).

**3. O fluxo tem efeito não linear na direção do próximo minuto?**
Não. Um único p-valor abaixo de 5% (o desequilíbrio do WIN, 0,011) não passa na correção por testes múltiplos, e a curva piora a previsão fora da amostra ([A6](#a6-o-fluxo-na-direção-notebook-seção-8)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 a 6**, com as features do HAR da amplitude do cap. 6 (agora em `src/dataset.py`). O alvo principal é o \|retorno\| do minuto seguinte; o GAM também é testado na volatilidade dos próximos 5, 15 e 30 minutos.
2. **Toda escolha de flexibilidade usa só o treino**, com três esquemas de validação cruzada: 10-fold com minutos sorteados (o do livro), 5-fold com blocos de pregões (o recomendado) e walk-forward a partir do 11º pregão. A regressão local, por custo, usa só os dois primeiros. Em cada fold, a base (nós nos quantis, escala) é ajustada no pedaço de ajuste.
3. **O R² de validação é a média do R² de cada fold**, como no cap. 6.
4. **As bases vêm do pacote do livro:** polinômios ortogonais, splines cúbicas e naturais do `ISLP`; splines suavizadas do `pygam` (25 funções de base com penalidade na segunda derivada, uma aproximação da spline suavizada exata, como no lab); regressão local do `lowess`, sem iterações robustas.
5. **Na spline suavizada, o λ de cada número de graus de liberdade é calibrado uma vez, no treino inteiro**, e usado igual em todos os folds.
6. **No GAM com splines naturais, todos os termos têm o mesmo número de graus de liberdade**, escolhido por validação cruzada. O teste de não linearidade separa, em cada spline, a parte que não é reta.
7. **Erros-padrão:** as bandas e os testes aparecem com a fórmula clássica (a do livro), com HAC e, nas bandas, com bootstrap por pregões; as diferenças no teste, com bootstrap por pregões do teste.

---

## Achados

### A1. O horário: polinômio e bandas de confiança (notebook, seção 1)
- **Sozinho, o horário explica 6,1% (WDO) e 7,4% (WIN) do \|retorno\| do minuto seguinte no teste**, com polinômios de grau 6 e 7 escolhidos por blocos de pregões. Os outros esquemas escolhem de grau 3 a 10, com resultados no teste entre 6,1% e 6,2% (WDO) e 7,1% e 7,6% (WIN).
- **O WDO é mais agitado na abertura e se acalma ao longo do dia; o WIN tem um pico entre 10h e 12h.** A probabilidade de o minuto seguinte ser extremo segue o mesmo desenho.
- **As bandas de confiança do livro são estreitas demais:** o erro-padrão da curva é 1,4 vez o da fórmula clássica com HAC e 3,9 vezes com bootstrap por pregões.

![O horário: polinômio com bandas de confiança e probabilidade de minuto extremo](../figures/ch07_polinomio_horario.png)

### A2. O horário: degraus e splines (notebook, seções 2 e 3)
- **Degraus, polinômio e splines dão quase o mesmo R²:** escolhidos por blocos de pregões, de 5,8% a 6,2% no WDO e de 7,4% a 8,0% no WIN. As faixas do cap. 3, escolhidas à mão, ficam um pouco atrás (5,7% e 7,1%).
- **Os minutos sorteados escolhem a spline mais flexível da grade (12 graus de liberdade), e o walk-forward, a mais rígida (3);** no teste, a diferença é de até 0,9 ponto.

![O horário: polinômio, degraus e spline natural](../figures/ch07_horario.png)

### A3. A amplitude: polinômio, splines, spline suavizada e regressão local (notebook, seções 3 a 5)
- **A relação é quase uma reta:** R² no teste de 12,1% (WDO) e 12,2% (WIN) com a reta, e de 12,8% e 12,2% com a melhor curva escolhida por blocos de pregões. A spline suavizada escolhida por validação cruzada fica com 3 graus de liberdade efetivos (o mínimo da grade), e a regressão local, com o maior span (80% dos minutos): as duas ficam na opção mais próxima de uma reta.
- **O polinômio explode nas pontas:** no WIN, o grau 8 escolhido pelo walk-forward tem R² de −449,9% no teste. A spline natural, que vira reta além dos nós extremos, fica entre 12,1% e 12,7% em todos os esquemas.
- **O GCV escolhe curvas flexíveis demais:** na spline suavizada, 17,0 (WDO) e 16,2 (WIN) graus de liberdade efetivos, com R² no teste de 6,0% e 6,7%, metade do da validação cruzada.

![A amplitude: polinômio, spline cúbica e spline natural com 8 graus de liberdade](../figures/ch07_amplitude.png)

### A4. GAM (notebook, seção 6)
- **No 1 minuto, o GAM com splines naturais não passa o HAR da amplitude linear:** 18,8% contra 19,4% no WDO e 16,7% contra 16,4% no WIN, diferenças de menos de 1,3 erro-padrão.
- **O GAM com λ pela GCV desaba:** o GCV escolhe o menor λ possível, e as curvas oscilam na cauda. No WIN, um minuto com amplitude de 120,8 bps recebe previsão de −127 bps, os 5 piores minutos respondem por 31,5% do erro quadrático, e o R² no teste é de −12,6%.
- **Quais termos são curvos:** com erro-padrão clássico, quase todos; com HAC, só o horário (p-valor < 0,0001) e a amplitude (0,011) no WIN.
- **No WIN, o GAM ganha dia a dia e com o horizonte:** +0,52 ponto por dia (2,6 erros-padrão, 16 de 23 dias), e +1,4, +4,0 e +6,9 pontos de R² na volatilidade dos próximos 5, 15 e 30 minutos (de 1,8 a 2,8 erros-padrão). O GAM com só o horário curvo leva quase todo esse ganho (+1,6, +4,3 e +6,5). No WDO, o GAM não ganha em nenhum desses testes.

![Efeitos parciais do GAM com splines naturais](../figures/ch07_gam.png)

### A5. GAM logístico (notebook, seção 7)
- **As curvas melhoram as probabilidades, não a ordenação:** a AUC fica a até 0,003 da logística linear, e o log-loss cai nos quatro casos, por até 3,6 erros-padrão. Boa parte do ganho vem só de acrescentar o horário.

### A6. O fluxo na direção (notebook, seção 8)
- **Nenhum efeito não linear sobrevive:** só o desequilíbrio do WIN tem p-valor abaixo de 5% (0,011; 0,016 na parte curva), acima do limite de Bonferroni para 16 testes (~0,003). O GAM tem R² de validação menor que o modelo linear em todos os esquemas e −1,83% no teste do WIN, e o retorno seguinte médio por decil de desequilíbrio não tem padrão.

---

## Apêndice técnico

**Dados.** `src/dataset.py`: `carregar_ampliado()`, com as médias da amplitude (`amp_media_5`, `amp_media_30`) e a lista `HAR_AMP`. No treino, 12.431 minutos de WDO e 12.315 de WIN; no teste, 5.628 e 5.554. Os alvos de volatilidade de h minutos são os do cap. 6 (`vol_fwd_h`).

**Modelos e métodos.**

| Seção | Método | Implementação |
|---|---|---|
| A1 | Polinômio e logística polinomial | `ISLP.transforms.Poly` (ortogonal), graus 1 a 10; `statsmodels` `OLS` e `Logit`; bandas pela fórmula clássica, HAC (5 defasagens) e bootstrap por pregões (500 e 300 sorteios) |
| A2 | Funções degrau | dummies de intervalo: as faixas do cap. 3 e k = 2 a 30 intervalos nos quantis do pedaço de ajuste |
| A2, A3 | Splines cúbica e natural | `ISLP.transforms.BSpline` e `NaturalSpline`, nós nos quantis, 2 a 12 graus de liberdade |
| A3 | Spline suavizada | `pygam.LinearGAM` com um termo `s` de 25 funções; λ para 3 a 16 graus de liberdade efetivos (`ISLP.pygam.degrees_of_freedom`, busca em escala log); GCV pelo `gridsearch` |
| A3 | Regressão local | `statsmodels` `lowess` linear, sem iterações robustas, span de 2% a 80%; previsão por interpolação da curva de ajuste |
| A4 | GAM | splines naturais por termo e mínimos quadrados (2 a 8 graus de liberdade por termo); `pygam` com λ pela GCV; não linearidade por teste de Wald na parte da spline ortogonal à reta |
| A5 | GAM logístico | `statsmodels` `Logit` nas bases de spline natural; AUC e log-loss, com erro-padrão por bootstrap de pregões |
| A6 | GAM na direção | splines naturais com 4 graus de liberdade; testes de Wald com HAC |

**Bibliotecas.** ISLP 0.6.0, pygam 0.12.0, statsmodels 0.15.0, scikit-learn 1.9.1, scipy 1.16.3, numpy 2.5.5, pandas 2.3.3, matplotlib 3.11.2. Sementes fixas em todos os sorteios.

**Verificações feitas.**
- As médias da amplitude em `src/dataset.py` reproduzem as do cap. 6 e passam no teste de vazamento por perturbação do futuro.
- O HAR da amplitude linear reproduz o R² no teste do cap. 6 (19,36% e 16,39%).
- O diagnóstico do GAM com GCV aponta os minutos que concentram o erro (seção 6 do notebook).
- Todas as escolhas usam só o treino; no walk-forward, só os pregões anteriores ao testado.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

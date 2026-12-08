# Cap. 7: Além da linearidade aplicado a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Todas as escolhas usam o treino (20/10 a 19/11, 22 pregões); o teste (23/11 a 04/12, 10 pregões) só confere. **Versão:** 06/12/2026. **Detalhamento e código:** [notebook do cap. 7](../notebooks/ch07_beyond_linearity.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#modelos-não-lineares-islp-cap-7).

---

## Perguntas respondidas

**1. A intensidade do minuto seguinte depende das features de forma curva?**
Do horário, sim; da amplitude, quase nada. A agitação ao longo do dia é curva: o WDO se acalma ao longo do pregão, e o WIN tem um pico entre 10h e 12h; sozinho, o horário explica de 6% a 8% do \|retorno\| do minuto seguinte ([A1](#a1-o-horário-polinômio-e-bandas-de-confiança-notebook-seção-1) e [A2](#a2-o-horário-degraus-e-splines-notebook-seções-2-e-3)). Já o \|retorno\| seguinte cresce quase em linha reta com a amplitude do minuto atual: as curvas escolhidas por blocos de pregões ganham menos de 1 ponto de R² da reta no WDO e nada no WIN ([A3](#a3-a-amplitude-polinômio-splines-spline-suavizada-e-regressão-local-notebook-seções-3-a-5)). Um GAM com a amplitude e o horário não passa o HAR da amplitude linear do cap. 6 no 1 minuto, mas, no WIN, ganha dia a dia e cada vez mais com o horizonte, por causa do horário: +6,9 pontos de R² na volatilidade dos próximos 30 minutos ([A4](#a4-gam-notebook-seção-6) e [A5](#a5-gam-logístico-notebook-seção-7)).

**2. Os procedimentos do livro para escolher e avaliar as curvas funcionam nestes dados?**
Em parte. As bandas de confiança da fórmula clássica, que supõem minutos independentes, ficam quase 4 vezes mais estreitas que as do bootstrap por pregões; o GCV, o atalho do livro para o LOOCV, escolhe curvas flexíveis demais e piora o teste; o teste de não linearidade com erro-padrão clássico acha curvas que somem com HAC. Os polinômios de grau alto explodem nas pontas, como o livro avisa, e as splines naturais resolvem isso. O que o livro diz sobre a base truncada e o backfitting se confirma. A validação cruzada por blocos de pregões continua sendo a recomendada, mas nenhum dos três esquemas percebe a armadilha dos dois relógios ([A1](#a1-o-horário-polinômio-e-bandas-de-confiança-notebook-seção-1), [A2](#a2-o-horário-degraus-e-splines-notebook-seções-2-e-3), [A3](#a3-a-amplitude-polinômio-splines-spline-suavizada-e-regressão-local-notebook-seções-3-a-5), [A4](#a4-gam-notebook-seção-6) e [A7](#a7-o-relógio-do-horário-notebook-seção-9)).

**3. O fluxo tem efeito não linear na direção do próximo minuto?**
Não. Um único p-valor abaixo de 5% (o desequilíbrio do WIN, 0,011) não passa na correção por testes múltiplos, e a curva piora a previsão fora da amostra ([A6](#a6-o-fluxo-na-direção-notebook-seção-8)).

**4. O pico de agitação acompanha o relógio de Nova York?**
No WIN, sim; no WDO, não. Quando os EUA saíram do horário de verão, em 01/11, o pico do WIN passou das 10h30 para as 11h30 de Brasília, junto com a abertura da bolsa de Nova York (p-valor de 0,00001 num teste de permutação por pregão). Mas há horários fixos no relógio de Brasília, como a abertura às 9h e a alta das 10h: na previsão, o relógio de Nova York sozinho piora o WIN, e acrescentá-lo ao de Brasília não melhora a previsão ([A7](#a7-o-relógio-do-horário-notebook-seção-9)).

**5. O efeito do horário se soma ao nível do dia ou o multiplica?**
Nestes dados, a versão somada basta: nem multiplicar o horário pelo nível do dia nem deixar os pesos do HAR da amplitude variarem ao longo do dia a supera. No 1 minuto, o HAR multiplicativo empata com o HAR linear, e só a versão somada ganha dia a dia; o multiplicativo só vai à frente na volatilidade dos próximos 30 minutos do WIN (+2,5 pontos de R², 1,5 erro-padrão), sem significância ([A4](#a4-gam-notebook-seção-6) e [A8](#a8-sazonalidade-multiplicativa-notebook-seção-10)).

**6. Por que o GAM logístico melhora o log-loss sem mudar a AUC?**
Porque, onde há ganho (WIN agitado e WDO extremo), ele está na calibração, não na resolução: as curvas corrigem o nível da probabilidade ao longo do dia, sem separar melhor os minutos de risco diferente. No WDO, todos os modelos superestimam a chance de minuto agitado no teste, de 7,6 a 8,6 pontos percentuais, um erro que aparece em todas as faixas de horário e que nenhuma das curvas corrige ([A9](#a9-calibração-do-gam-logístico-notebook-seção-11)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 a 6**, com as features do HAR da amplitude do cap. 6 (agora em `src/dataset.py`). O alvo principal é o \|retorno\| do minuto seguinte; o GAM também é testado na volatilidade dos próximos 5, 15 e 30 minutos.
2. **Toda escolha de flexibilidade usa só o treino**, com três esquemas de validação cruzada: 10-fold com minutos sorteados (o do livro), 5-fold com blocos de pregões (o recomendado) e walk-forward a partir do 11º pregão. A regressão local, por custo, usa só os dois primeiros. Em cada fold, a base (nós nos quantis, escala) é ajustada no pedaço de ajuste.
3. **O R² de validação é a média do R² de cada fold**, como no cap. 6.
4. **As bases vêm do pacote do livro:** polinômios ortogonais, splines cúbicas e naturais do `ISLP`; splines suavizadas do `pygam` (25 funções de base com penalidade na segunda derivada, uma aproximação da spline suavizada exata, como no lab); regressão local do `lowess`, sem iterações robustas.
5. **Na spline suavizada, o λ de cada número de graus de liberdade é calibrado uma vez, no treino inteiro**, e usado igual em todos os folds. A grade vai de 2 graus de liberdade (λ = ∞, a reta) a 16. A flexibilidade é reportada em graus de liberdade efetivos, porque λ não tem escala própria (A3).
6. **No GAM com splines naturais, todos os termos têm o mesmo número de graus de liberdade**, escolhido por validação cruzada. O teste de não linearidade separa, em cada spline, a parte que não é reta.
7. **Erros-padrão:** as bandas e os testes aparecem com a fórmula clássica (a do livro), com HAC e, nas bandas, com bootstrap por pregões; as diferenças no teste, com bootstrap por pregões do teste.
8. **O relógio de Nova York** é calculado a partir do horário de Brasília com o fuso `America/New_York` (`minuto_ny`, em `src/dataset.py`): a abertura de Nova York caiu às 10h30 de Brasília até 30/10 e às 11h30 a partir de 03/11. No treino, são 9 pregões no primeiro período e 13 no segundo; o teste todo é do segundo. As descrições da seção 9 usam a agitação relativa ao pregão (o \|retorno\| seguinte dividido pela média do pregão) e deixam 26/10 de fora.
9. **A hipótese do relógio surgiu de uma olhada nos 32 pregões, inclusive os do teste, antes do notebook.** O teste continua conferindo os modelos, mas não é uma confirmação às cegas dessa hipótese.
10. **O fator multiplicativo** é estimado com a amplitude de cada minuto relativa à média do seu pregão, por splines naturais no relógio de Brasília, no de Nova York ou nos dois, sempre no pedaço de ajuste. Nos horizontes de 5 a 30 minutos, ele é escolhido de novo por blocos de pregões, no próprio alvo.
11. **Calibração:** a decomposição do Brier usa 10 faixas de probabilidade com o mesmo número de minutos; o erro de nível por horário usa as faixas do cap. 3.
12. **Base truncada, backfitting e interação** usam as mesmas bases das splines e do GAM com splines naturais. A interação acrescenta à versão somada cada feature do HAR da amplitude vezes uma spline natural do minuto, com 2 a 6 graus de liberdade escolhidos por validação cruzada.

---

## Achados

### A1. O horário: polinômio e bandas de confiança (notebook, seção 1)
- **Sozinho, o horário explica 6,1% (WDO) e 7,4% (WIN) do \|retorno\| do minuto seguinte no teste**, com polinômios de grau 6 e 7 escolhidos por blocos de pregões. Os outros esquemas escolhem de grau 3 a 10, com resultados no teste entre 6,1% e 6,2% (WDO) e 7,1% e 7,6% (WIN).
- **O WDO é mais agitado na abertura e se acalma ao longo do dia; o WIN tem um pico entre 10h e 12h.** A probabilidade de o minuto seguinte ser extremo segue o mesmo desenho.
- **As bandas de confiança do livro, que supõem minutos independentes, ficam quase 4 vezes mais estreitas que as do bootstrap por pregões:** o erro-padrão da curva é 1,4 (WDO) e 1,5 (WIN) vez o da fórmula clássica com HAC e 3,9 vezes com bootstrap por pregões.

![O horário: polinômio com bandas de confiança e probabilidade de minuto extremo](../figures/ch07_polinomio_horario.png)

### A2. O horário: degraus e splines (notebook, seções 2 e 3)
- **Degraus, polinômio e splines dão quase o mesmo R²:** escolhidos por blocos de pregões, de 5,8% a 6,2% no WDO e de 7,4% a 8,0% no WIN. As faixas do cap. 3, escolhidas à mão, ficam um pouco atrás (5,7% e 7,1%).
- **Os minutos sorteados escolhem a spline mais flexível da grade (12 graus de liberdade), e o walk-forward, a mais rígida (3);** no teste, a diferença fica abaixo de 1 ponto (no WIN, 8,0% contra 7,1% na spline cúbica).
- **A base truncada do livro dá a mesma spline cúbica que a B-spline** (previsões a no máximo 10⁻⁸ bp uma da outra), mas com número de condição de 5 × 10⁸ a 1,2 × 10⁹, contra 20 a 40: é por isso que os pacotes usam B-splines.

![O horário: polinômio, degraus e spline natural](../figures/ch07_horario.png)

### A3. A amplitude: polinômio, splines, spline suavizada e regressão local (notebook, seções 3 a 5)
- **A relação é quase uma reta:** R² no teste de 12,1% (WDO) e 12,2% (WIN) com a reta, e de 12,7% a 12,8% (WDO) e 12,1% a 12,2% (WIN) com as curvas escolhidas por blocos de pregões. Na spline suavizada, a validação cruzada escolhe a própria reta (λ = ∞) nos três esquemas do WDO e com minutos sorteados e blocos no WIN; só o walk-forward do WIN fica com 8 graus de liberdade (λ = 10,4). A regressão local fica com o maior span (80% dos minutos).
- **O polinômio explode nas pontas:** no WIN, o grau 8 escolhido pelo walk-forward tem R² de −449,9% no teste. A spline natural, que vira reta além dos nós extremos, fica entre 12,1% e 12,7% em todos os esquemas.
- **O GCV escolhe curvas flexíveis demais:** na spline suavizada, λ de 0,0010 (WDO, o menor da grade) e 0,0036 (WIN), ou seja, 17,0 e 16,2 graus de liberdade efetivos, com R² no teste de 6,0% e 6,7%, metade do da reta escolhida pela validação cruzada.
- **O λ não tem escala própria:** no `pygam`, ele não depende das unidades (no WDO, o λ de 3 graus de liberdade, 3.409, dá os mesmos 3,00 com a amplitude em porcentagem), mas depende do número de minutos (2,78 com só a primeira metade do treino). Por isso a flexibilidade aparece em graus de liberdade.

![A amplitude: polinômio, spline cúbica e spline natural com 8 graus de liberdade](../figures/ch07_amplitude.png)

### A4. GAM (notebook, seção 6)
- **No 1 minuto, o GAM com splines naturais não passa o HAR da amplitude linear:** 18,8% contra 19,4% no WDO e 16,7% contra 16,4% no WIN, diferenças de menos de 1,3 erro-padrão.
- **O GAM com λ pela GCV desaba:** o GCV escolhe o menor λ da grade, e o problema aparece na cauda. No WIN, um minuto com amplitude de 120,8 bps recebe previsão de −127 bps, os 5 piores minutos respondem por 31,5% do erro quadrático, e o R² no teste é de −12,6%.
- **Quais termos são curvos:** com erro-padrão clássico, quase todos; com HAC, só o horário (p-valor < 0,0001) e a amplitude (0,011) no WIN.
- **No WIN, o GAM ganha dia a dia e com o horizonte:** +0,52 ponto por dia (2,6 erros-padrão, 16 de 23 dias), e +1,4, +4,0 e +6,9 pontos de R² na volatilidade dos próximos 5, 15 e 30 minutos (de 1,8 a 2,8 erros-padrão). O GAM com só o horário curvo leva quase todo esse ganho (+1,6, +4,3 e +6,5). No WDO, o GAM não ganha em nenhum desses testes.
- **O backfitting chega ao ajuste conjunto, mas devagar:** uma passada só dá R² no treino de 18,3% contra 22,4% (WDO) e 23,8% contra 27,6% (WIN); com 200 ciclos, a diferença some. Os termos da amplitude têm correlação de até 0,85 (WDO) e 0,89 (WIN) com os outros.
- **Deixar o peso das features do HAR mudar ao longo do dia não ajuda:** a validação por blocos prefere a versão somada nos dois ativos, e, no teste, a interação fica a no máximo 0,8 erro-padrão dela em todos os horizontes.

![Efeitos parciais do GAM com splines naturais](../figures/ch07_gam.png)

### A5. GAM logístico (notebook, seção 7)
- **As curvas melhoram as probabilidades, não a ordenação:** a AUC fica a até 0,003 da logística linear, e o log-loss cai nos quatro casos, por até 3,6 erros-padrão. Boa parte do ganho vem só de acrescentar o horário. O [A9](#a9-calibração-do-gam-logístico-notebook-seção-11) mostra de onde vem esse ganho.

### A6. O fluxo na direção (notebook, seção 8)
- **Nenhum efeito não linear sobrevive:** só o desequilíbrio do WIN tem p-valor abaixo de 5% (0,011; 0,016 na parte curva), acima do limite de Bonferroni para 16 testes (~0,003). O GAM tem R² de validação menor que o modelo linear em todos os esquemas e −1,83% no teste do WIN, e o retorno seguinte médio por decil de desequilíbrio não tem padrão.

### A7. O relógio do horário (notebook, seção 9)
- **No WIN, o pico andou uma hora junto com Nova York, e o pregão não mudou de horário** (o último minuto é 18:28 no WDO e 18:23 no WIN, com uma única exceção). Até 30/10, a meia hora mais agitada era a das 10h30 (1,88 vez a média do pregão; pico em 5 de 8 pregões); de 03/11 a 19/11, a das 11h30 (1,82; pico em 10 de 13). Por pregão, a agitação das 10h30 às 11h30 menos a das 11h30 às 12h30 é positiva em 8 de 8 pregões antes da mudança e em 3 de 13 depois (p-valor de 0,00001 por permutação; 0,0006 contra os pregões do teste). No WDO, não há deslocamento (p-valores de 0,21 e 0,41).
- **Às 10h, o WIN fica agitado nos três períodos** (de 1,41 a 1,62 vez a média do pregão): esse horário fica fixo no relógio de Brasília.
- **Na previsão, o relógio de Brasília continua sendo o melhor ponto de partida.** Com o HAR da amplitude, o relógio de Nova York sozinho piora o WIN de −0,3 ponto de R² (1 minuto) a −5,2 pontos (30 minutos), de 2,1 a 3,1 erros-padrão; acrescentá-lo ao de Brasília não melhora a previsão. Na forma do dia (agitação relativa), os dois juntos ganham por pouco no teste do WIN (8,8% contra 8,7%).
- **A armadilha dos dois relógios:** com o \|retorno\| como alvo, o modelo com os dois relógios tem 15,7% de R² na validação por blocos do WIN e 4,8% no teste, contra 8,3% e 7,4% do relógio de Brasília. Como a diferença entre os relógios muda em 01/11, ela funciona como uma dummy de período: o modelo prevê, em média, o nível dos pregões de novembro do treino (3,09 bps no WIN), e o teste teve 3,74. Nenhum dos três esquemas de validação percebe isso: dentro do treino, a dummy escondida acerta.

![Agitação relativa no relógio de Brasília e no de Nova York, antes e depois do fim do horário de verão americano](../figures/ch07_relogio.png)

### A8. Sazonalidade multiplicativa (notebook, seção 10)
- **No 1 minuto, o modelo multiplicativo empata com o HAR linear:** de 19,36% a 19,47% no teste do WDO (19,36% do HAR linear) e de 16,50% a 16,61% no WIN (16,39%). Dia a dia, ganha +0,01 ponto no WDO e +0,06 no WIN (menos de 1 erro-padrão), contra +0,42 da versão somada no WIN (3,0 erros-padrão).
- **Só em 30 minutos, no WIN, vai à frente da versão somada:** 48,3% de R² no teste, +9,0 pontos sobre o HAR linear (4,3 erros-padrão) e +2,5 sobre o somado (1,5 erro-padrão). Em 1 e 5 minutos, fica um pouco atrás do somado (menos de 1 erro-padrão); em 15, empata. No WDO, nenhuma versão do horário passa de 2 erros-padrão sobre o HAR linear.
- **Todas as previsões ficam positivas** (a menor, 0,79 bp): as previsões negativas do A4 vieram do GAM com λ pela GCV.

### A9. Calibração do GAM logístico (notebook, seção 11)
- **O ganho está na calibração, não na resolução.** No WIN agitado, o Brier cai 3,1 (×1.000; 4,6 erros-padrão), com o termo de calibração de 2,95 para 0,90 e a resolução de 24,70 para 24,74; no WDO extremo, cai 1,5 (2,4 erros-padrão). O erro de nível entre as faixas de horário cai de 4,4 para 1,6 pontos percentuais no WIN agitado e de 2,4 para 1,1 no WDO extremo.
- **No WDO agitado, todos os modelos superestimam a chance de minuto agitado no teste,** de 7,6 a 8,6 pontos percentuais. O erro aparece em todas as faixas de horário, e nenhuma das curvas o corrige.
- **No WIN extremo, o GAM fica confiante demais** (inclinação de calibração de 0,79).

![Diagramas de calibração e erro de nível por faixa de horário](../figures/ch07_calibracao.png)

---

## Apêndice técnico

**Dados.** `src/dataset.py`: `carregar_ampliado()`, com as médias da amplitude (`amp_media_5`, `amp_media_30`), a lista `HAR_AMP` e `minuto_ny` (minutos desde a abertura de Nova York, com o horário de verão americano). No treino, 12.431 minutos de WDO e 12.315 de WIN; no teste, 5.628 e 5.554. Os alvos de volatilidade de h minutos são os do cap. 6 (`vol_fwd_h`).

**Modelos e métodos.**

| Seção | Método | Implementação |
|---|---|---|
| A1 | Polinômio e logística polinomial | `ISLP.transforms.Poly` (ortogonal), graus 1 a 10; `statsmodels` `OLS` e `Logit`; bandas pela fórmula clássica, HAC (5 defasagens) e bootstrap por pregões (500 e 300 sorteios) |
| A2 | Funções degrau | dummies de intervalo: as faixas do cap. 3 e k = 2 a 30 intervalos nos quantis do pedaço de ajuste |
| A2 | Base truncada | $x, x^2, x^3$ e $(x - \xi)^3_+$ nos nós internos da `BSpline` do ISLP; número de condição por `numpy.linalg.cond` |
| A2, A3 | Splines cúbica e natural | `ISLP.transforms.BSpline` e `NaturalSpline`, nós nos quantis, 2 a 12 graus de liberdade |
| A3 | Spline suavizada | `pygam.LinearGAM` com um termo `s` de 25 funções; λ para 3 a 16 graus de liberdade efetivos (`ISLP.pygam.degrees_of_freedom`, busca em escala log) e λ = ∞ (a reta de mínimos quadrados, 2 graus de liberdade); GCV pelo `gridsearch` |
| A3 | Regressão local | `statsmodels` `lowess` linear, sem iterações robustas, span de 2% a 80%; previsão por interpolação da curva de ajuste |
| A4 | GAM | splines naturais por termo e mínimos quadrados (2 a 8 graus de liberdade por termo); `pygam` com λ pela GCV; não linearidade por teste de Wald na parte da spline ortogonal à reta |
| A4 | Backfitting e interação | backfitting nos resíduos parciais, com as bases de spline natural centradas, até 200 ciclos; interação: cada feature do HAR da amplitude vezes uma spline natural do minuto (2 a 6 graus de liberdade), somada à versão aditiva |
| A5 | GAM logístico | `statsmodels` `Logit` nas bases de spline natural; AUC e log-loss, com erro-padrão por bootstrap de pregões |
| A6 | GAM na direção | splines naturais com 4 graus de liberdade; testes de Wald com HAC |
| A7 | Relógio do horário | `minuto_ny` pelo fuso `America/New_York` do pandas; splines naturais em um ou dois relógios (3 a 12 graus de liberdade cada), ajustadas nas médias por horário; teste de permutação exato por pregão |
| A8 | Sazonalidade multiplicativa | fator por splines naturais na amplitude relativa ao pregão (Andersen e Bollerslev, 1997), 3 a 12 graus de liberdade; HAR da amplitude dessazonalizado por mínimos quadrados; fator escolhido por blocos de pregões em cada horizonte |
| A9 | Calibração | decomposição do Brier em 10 faixas (Murphy, 1973); erro de nível por faixa de horário; inclinação de calibração (`statsmodels` `Logit`); diferenças de Brier com erro-padrão por bootstrap de pregões |

**Bibliotecas.** ISLP 0.6.0, pygam 0.12.0, statsmodels 0.15.0, scikit-learn 1.9.1, scipy 1.16.3, numpy 2.5.5, pandas 2.3.3, matplotlib 3.11.2. Sementes fixas em todos os sorteios.

**Verificações feitas.**
- As médias da amplitude em `src/dataset.py` reproduzem as do cap. 6 e passam no teste de vazamento por perturbação do futuro.
- O HAR da amplitude linear reproduz o R² no teste do cap. 6 (19,36% e 16,39%).
- O diagnóstico do GAM com GCV aponta os minutos que concentram o erro (seção 6 do notebook).
- `minuto_ny` tem teste unitário com datas dos dois lados do fim do horário de verão americano e da volta dele, em março de 2027.
- A base truncada reproduz a spline cúbica da B-spline com os mesmos nós, e o backfitting converge para o ajuste conjunto do GAM.
- O ajuste das curvas de horário nas médias por horário reproduz os mínimos quadrados nos minutos, e, com o fator igual a 1, as médias móveis dessazonalizadas reproduzem as de `src/dataset.py` (conferências no notebook).
- Todas as escolhas usam só o treino; no walk-forward, só os pregões anteriores ao testado.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

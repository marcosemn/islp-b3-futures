# Cap. 5: Métodos de reamostragem aplicados a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Validação cruzada e bootstrap dentro do treino (20/10 a 19/11, 22 pregões); o teste (23/11 a 04/12, 10 pregões) só confere. **Versão:** 05/12/2026. **Detalhamento e código:** [notebook do cap. 5](../notebooks/ch05_resampling.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#reamostragem-islp-cap-5).

---

## Perguntas respondidas

**1. A validação cruzada do livro, que sorteia minutos, serve para estes dados?**
Não. Ela estima o R² do KNN de 2,3 a 6,7 pontos acima do que ele teve no teste; separando blocos de pregões, a diferença cai para 1,1 (WDO) e 2,2 pontos (WIN). Sortear minutos também esconde o risco de extrapolar (polinômios que explodem num dia novo) e puxa a escolha para modelos mais complexos ([A1](#a1-conjunto-de-validação-e-loocv), [A2](#a2-k-fold-e-as-variantes-para-séries-temporais) e [A5](#a5-escolha-honesta-de-modelo)).

**2. Qual bootstrap mede a incerteza certa numa série encadeada?**
Depende da estatística. Para a direção do preço, o bootstrap comum basta, porque o problema é só a heterocedasticidade. Para a volatilidade, a dependência dura o pregão inteiro: sorteando pregões, o erro-padrão da inclinação do cap. 3 é 2,6 vezes o HAC, e o do \|retorno\| médio, 8 vezes o do bootstrap comum. Numa simulação em que a resposta é conhecida, o bootstrap comum cobre 58% em vez de 95%, e os blocos longos chegam a 89% ([A4](#a4-bootstrap-para-dados-dependentes)).

**3. Escolhendo sem olhar o teste, os resultados dos capítulos anteriores se mantêm?**
Sim, na ordem dos modelos. O K do KNN escolhido por blocos de pregões tem R² de 12,3% (WDO) e 11,9% (WIN) no teste, contra 12,3% e 12,3% do K escolhido olhando o teste no cap. 2. A validação cruzada confirma que o HAR supera as 9 features. O nível do R² estimado, porém, erra: no WIN, 21,8% a 25,0% estimados para o HAR e 12,9% no teste ([A2](#a2-k-fold-e-as-variantes-para-séries-temporais) e [A5](#a5-escolha-honesta-de-modelo)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 a 4.** As 9 features, os alvos e a divisão por data vêm de `src/dataset.py`. Toda a validação cruzada e todo o bootstrap usam só o treino, exceto a curtose (os 32 pregões, como no notebook 00).
2. **Cinco esquemas de validação.** LOOCV; 10-fold com minutos sorteados (o do livro); 5-fold por blocos de pregões consecutivos; o mesmo com embargo de 1 pregão depois de cada bloco; e *walk-forward*, que ajusta com os pregões anteriores e valida do 11º ao 22º pregão do treino. Features e alvos não atravessam a noite, então separar pregões evita que um minuto do ajuste "enxergue" um da validação.
3. **A medida é o R² fora da amostra (%), como no cap. 2,** somando os erros de todos os folds, com a média do pedaço de ajuste como referência. Na classificação, a taxa de erro.
4. **Os bootstraps por blocos ficam dentro de um pregão.** Os blocos móveis têm L de 5 a 120 minutos; o estacionário tem tamanho médio de 30 minutos e dá a volta dentro do pregão. São 1.000 reamostragens (300 no estacionário e 2.000 no α e nos intervalos de confiança).
5. **A simulação GARCH usa parâmetros escolhidos, não estimados:** persistência de 0,95, 300 séries de 2.000 passos. Ela mostra o comportamento dos métodos quando a resposta é conhecida, não reproduz os dados.
6. **A carteira de variância mínima usa só os retornos de 1 minuto.** Ignora o tamanho dos contratos, as margens e os custos.
7. **O experimento sobre o k usa minutos sorteados de propósito** (200 amostras de 200 minutos), para separar o efeito do k do efeito da dependência.
8. **A seleção de features escolhe 10 de 180 candidatas** pela correlação com o retorno seguinte, numa regressão linear, no treino inteiro e nos 3 primeiros pregões.

---

## Achados

### A1. Conjunto de validação e LOOCV
- **A estimativa muda com a divisão, e muito mais sorteando pregões.** Num polinômio de grau 1 no \|retorno\| atual, o R² de validação varia de 6,2% a 10,7% (WDO) entre 10 divisões por minuto e de 3,5% a 11,4% entre 10 divisões por pregão.
- **Sorteando minutos, polinômios de grau alto quase sempre parecem inofensivos.** Com minutos sorteados, só 1 das 20 divisões explode (no WDO, com −70% no grau 5); com pregões sorteados, o R² médio de validação no grau 5 é −188% (WDO) e −5.434% (WIN): quando os minutos de \|retorno\| extremo ficam só na validação, o polinômio extrapola.
- **A fórmula do LOOCV com a alavancagem é exata** (diferença de $10^{-14}$ bp para os reajustes feitos na marra). O LOOCV dá quase o mesmo que o 10-fold por minutos, e os dois escolhem o grau 5. O 5-fold por pregões vê o risco (−14% no grau 5 do WDO e −15.571% no do WIN) e escolhe os graus 2 (WDO) e 3 (WIN), perto do melhor no teste. Neste teste, o grau 5 não explode (6,1% nos dois ativos); com 27 pregões, quando 19/11 estava no teste, dava −24% no WDO.

![Conjunto de validação: 10 divisões por minutos e por pregões](../figures/ch05_conjunto_validacao.png)

### A2. k-fold e as variantes para séries temporais
- **Minutos sorteados superestimam o R² do KNN.** LOOCV e 10-fold por minutos estimam 14,8% e 14,6% (WDO) e 17,7% e 17,3% (WIN); os K escolhidos tiveram 12,3% (WDO) e 11,0% e 11,9% (WIN) no teste. O 5-fold por pregões estima 13,5% e 14,1%, e o K escolhido teve 12,3% e 11,9%.
- **O vazamento entre minutos vizinhos vale 1,2 (WDO) e 3,2 pontos (WIN)** dentro do próprio treino, e favorece modelos flexíveis: no WIN, o LOOCV escolhe K = 20 (11,0% no teste), e os blocos, K = 50 (11,9%).
- **O walk-forward escolheu K = 100 (WDO) e 500 (WIN), piores no teste** (12,2% e 10,8%). Ele validou só 04/11 a 19/11, e nesses pregões só saber o nível de agitação de cada dia já daria R² de 8,8% e 13,3%. Não usar o futuro é necessário, mas o período validado precisa se parecer com o de uso.
- **O embargo de 1 pregão muda pouco:** mesmo K e estimativas 0,1 a 0,2 ponto menores que os blocos sem embargo.

![R² do KNN conforme a flexibilidade, por esquema de validação](../figures/ch05_knn_esquemas.png)

### A3. Escolha do k e validação cruzada na classificação
- **O viés para cima some com k maior, como no livro;** a variância não sobe com o LOOCV na regressão linear. Com k = 2, o erro estimado fica 0,45 bps² (WDO, 7%) e 0,91 bps² (WIN, 5%) acima do verdadeiro; com k = 10, −0,03 e −0,35. O LOOCV tem a menor raiz do erro quadrático médio (2,33 e 6,73 bps²).
- **A incerteza da estimativa vem das caudas gordas:** no WIN, o desvio-padrão do erro estimado com 200 minutos é quase metade do próprio erro.
- **Na classificação de `agitado`, sortear minutos repete o erro de treino** (38,3% nos dois, na logística do WDO), e separar pregões mede um erro maior (39,9%). No teste, a logística errou 38,6% no WDO, entre os dois, e 37,2% no WIN, onde os blocos acertaram (37,3%). No KNN, o erro de validação cai até K = 100 e fica quase plano depois: escolher K entre 200 e 1.000 muda o erro em décimos de ponto.

![Erro de treino, de validação cruzada e de teste na classificação](../figures/ch05_classificacao.png)

### A4. Bootstrap para dados dependentes
- **O bootstrap comum reproduz o erro-padrão robusto à heterocedasticidade** (0,0181 contra 0,0176 do HC1 na inclinação do cap. 3), não o clássico (0,0086).
- **Para a volatilidade, o erro-padrão cresce com o bloco até o pregão inteiro.** Na inclinação do cap. 3: 0,019 com blocos de 5 minutos (perto do HAC), 0,028 com 30, 0,040 com 120 e 0,050 por pregões. A estatística t cai de 15,1 (HAC) para 5,9. No \|retorno\| médio do WIN: 0,040 no comum e 0,338 por pregões.
- **Para a direção, blocos não aumentam o erro-padrão.** Na reversão do WDO, o clássico dá t = −2,3; HC1, HAC e bootstrap comum, t ≈ −1,1; por pregões, t = −1,8.
- **Na simulação GARCH, o bootstrap comum cobre 58% no nível de volatilidade;** blocos de 10, 50 e 200 passos cobrem 73%, 87% e 89%, e o estacionário, 86%. Na autocorrelação dos retornos, o comum cobre 95%, e a fórmula clássica, 88%.
- **Intervalos de confiança:** a curtose de 1 minuto tem intervalo de 95% por pregões de 8,1 a 15,3 (WDO) e de 9,8 a 23,4 (WIN). O intervalo percentil do WIN é assimétrico, porque as reamostragens sem 26/10 têm curtose menor.
- **O bootstrap não estima erro de previsão:** cada amostra contém 63,2% dos minutos, e o KNN com K = 1 pareceria ter R² de +48% (−70% no teste). O *out-of-bag* dá −39,5%, perto do 5-fold por pregões (−47,7%).

### A5. Escolha honesta de modelo
- **O K do KNN do cap. 2, escolhido por blocos de pregões, é 50 nos dois ativos,** com 12,3% e 11,9% no teste, contra 12,3% e 12,3% do K escolhido olhando o teste.
- **Entre as especificações lineares dos caps. 3 e 4, todos os esquemas preferem o HAR às 9 features** (20,5% contra 15,6% no WDO e 24,6% contra 15,3% no WIN, no 5-fold por pregões). Os minutos sorteados e o walk-forward escolhem especificações com faixas de horário; os blocos, sem elas (9 features + HAR no WDO, o HAR puro no WIN). No teste, todas as escolhas ficam a até 1 ponto da melhor; no WIN, esse ponto é o das faixas que os blocos tiraram.
- **O nível estimado erra mais que a ordem:** no WIN, 21,8% a 25,0% estimados para o HAR, 12,9% no teste.

### A6. Seleção de features antes da validação
- **Com poucos dados, escolher as features antes da validação inventa sinal.** Nos 3 primeiros pregões, com 180 colunas de ruído puro, o R² de validação é +2,25% (WDO) e +2,58% (WIN) do jeito errado e −3,82% e −2,92% do jeito certo (seleção dentro de cada fold); no teste, −1,44% e −2,29%. Com 180 defasagens reais do próprio retorno, do fluxo e do outro ativo, o padrão é o mesmo (+1,14% e +0,53% contra −5,28% e −4,75%).
- **Com o treino inteiro, o efeito encolhe, mas não some** (+0,35% e +0,10% do jeito errado com ruído puro).
- **As defasagens escolhidas não têm sentido econômico** (o retorno do outro ativo 52, 49 e 41 minutos atrás, no WDO) e mudam de uma amostra para outra.

### A7. Carteira de variância mínima entre WDO e WIN
- **A fração em WDO que minimiza o risco é 0,644;** o desvio-padrão de 1 minuto cai para 2,33 bps, contra 3,71 (só WDO) e 5,72 (só WIN), pela correlação de −0,45.
- **O erro-padrão depende do bootstrap:** 0,0072 no comum, 0,0120 com blocos de 30 minutos e 0,0210 por pregões. Pregão a pregão, a fração varia de 0,45 a 0,76, e os quatro últimos pregões do treino ficam abaixo de 0,6.
- **Nenhum deles antecipou o teste:** o α ideal no teste foi 0,570, e a carteira com o α do treino teve desvio-padrão de 2,53 bps, o mesmo da meio a meio (2,52).

![Fração em WDO: bootstrap comum e estimativas por pregão](../figures/ch05_alfa.png)

---

## Apêndice técnico

**Dados.** `src/dataset.py` (`carregar` e `dividir`), os mesmos dos caps. 2 a 4. No treino, 12.431 minutos de WDO e 12.315 de WIN. As candidatas da seção 6 (defasagens de 1 a 60 minutos, sem atravessar a noite, com zero onde não há minuto anterior no pregão), as médias do HAR e as faixas de horário são montadas no notebook.

**Modelos e métodos.**

| Seção | Método | Implementação |
|---|---|---|
| 1, 2 | Polinômios no \|retorno\| atual; LOOCV pela alavancagem | `numpy.linalg.lstsq`; $h_i$ da diagonal de $X(X^\top X)^{-1}X^\top$ |
| 3, 5, 7.5 | KNN para todos os K de uma vez | `NearestNeighbors` com o K máximo e somas acumuladas dos vizinhos; padronização ajustada em cada pedaço de ajuste |
| 4 | Viés e variância do k | 200 amostras de 200 minutos; regressão linear com as 9 features |
| 5 | Logística com polinômio | `LogisticRegression` sem penalização sobre features padronizadas |
| 6 | Seleção por correlação | 10 de 180 candidatas, com a seleção feita fora ou dentro de cada fold |
| 7 | Bootstrap | estatísticas escritas como funções de somas; o bootstrap soma blocos já somados (comum: contagens multinomiais; blocos móveis; estacionário com tamanho geométrico; pregões) |
| 7.3 | Simulação GARCH(1,1) | $\omega = 0{,}05$, $a = 0{,}10$, $b = 0{,}85$; valor verdadeiro do \|r\| médio numa série de 400 mil passos |
| 7.2 | Erros-padrão de fórmula | `statsmodels` OLS: clássico, `HC1` e HAC com 5 defasagens |

**Bibliotecas.** scikit-learn 1.9.1, statsmodels 0.15.0, pandas 2.3.3, numpy 2.5.5, matplotlib 3.11.2. Sementes fixas em todos os sorteios.

**Verificações feitas.**
- A fórmula do LOOCV coincide com 300 reajustes feitos na marra (diferença de $10^{-14}$ bp).
- O KNN calculado com somas acumuladas coincide com o `KNeighborsRegressor` do scikit-learn (diferença máxima de $2 \times 10^{-14}$ bps, para K de 5 a 2.000, nos dois ativos).
- A curtose calculada pelo bootstrap a partir de somas é a mesma do notebook 00 (11,31 e 18,89).
- Todas as escolhas usam só o treino; no walk-forward, só os pregões anteriores ao validado.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

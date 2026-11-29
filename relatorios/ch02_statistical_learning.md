# Cap. 2: Statistical Learning aplicado a WDO e WIN

**Amostra:** 27 pregões, de 20/10 a 27/11/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Treino de 20/10 a 16/11 (19 pregões) e teste de 17/11 a 27/11 (8 pregões). **Versão:** 29/11/2026. **Detalhamento e código:** [notebook do cap. 2](../notebooks/ch02_statistical_learning.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#aprendizado-estatístico-islp-cap-2).

---

## Perguntas respondidas

**1. A direção do próximo minuto é previsível com estas features?**
Não. O melhor modelo de regressão tem R² fora da amostra de 0,00% (WDO) e −0,04% (WIN), ou seja, empata com prever a média, e o classificador KNN não bate de forma confiável o chute de prever sempre a mesma classe ([A1](#a1-fx-e-erro-irredutível), [A3](#a3-flexibilidade-e-erro-de-teste) e [A5](#a5-classificação)).

**2. Um modelo mais flexível prevê melhor a intensidade do próximo minuto?**
Não necessariamente. No WDO, a regressão linear ganha do melhor KNN (15,7% contra 12,9% de R² fora da amostra). No WIN, o KNN fica à frente (12,3% contra 9,8%), mas com o K escolhido olhando o próprio teste ([A3](#a3-flexibilidade-e-erro-de-teste) e [A7](#a7-interpretabilidade-e-estabilidade)).

**3. Acrescentar features ajuda o KNN?**
Não. Com 9 features, a vizinhança que contém 10% dos minutos já cobre ~60% da distância típica entre dois minutos, e 50 features de ruído tiram metade ou mais do R² do KNN, contra quase nada da regressão linear ([A2](#a2-dimensionalidade)).

---

## Premissas

1. **Os mesmos dados nos capítulos 2 e 3.** Barras de 1 minuto do vencimento principal, com 9 features conhecidas no fechamento do minuto (retornos e \|retornos\| atuais e defasados, desequilíbrio de agressão, volume e horário) e dois alvos do minuto seguinte: a **direção** (retorno) e a **intensidade** (\|retorno\|), em bps. Defasagens e alvos não atravessam a noite nem pausas. A preparação está em `src/dataset.py`.
2. **Treino e teste são separados por data, nunca por sorteio.** Os primeiros 70% dos pregões vão para o treino. Sortear minutos colocaria o futuro no treino.
3. **Nada do teste entra no ajuste.** A padronização das features e o limiar de "minuto agitado" (a mediana do treino) são calculados só no treino.
4. **A medida de erro é relativa a não saber nada.** O MSE de cada modelo é dividido pelo de prever sempre a média do treino; 1 menos essa razão é o R² fora da amostra. Valores negativos indicam um modelo pior que a média.
5. **O K do KNN foi escolhido olhando o teste.** Isso deixa os resultados do KNN otimistas e favorece o KNN nas comparações com a regressão linear. *Testado:* no [cap. 5](ch05_resampling.md), com K escolhido por validação cruzada em blocos de pregões, o R² no teste é 12,9% (WDO) e 12,1% (WIN), contra 12,9% e 12,3%.
6. **As simulações usam um f hipotético construído com os dados reais.** Na decomposição viés-variância e no classificador de Bayes, o f "verdadeiro" é uma curva estimada nos dados (linear para a direção, KNN com K=500 para a intensidade), e o ruído são resíduos reais sorteados, independentes de X. Para a intensidade, essa curva achata nos extremos por viés de borda do KNN (A1), então ela é plausível, mas não é o f real.
7. **Uma única divisão treino/teste.** Os resultados dependem de quais pregões caíram no teste. *Testado:* com 20 e com 22 pregões, o ranking dos modelos era outro (A7). O [cap. 4](ch04_classification.md) refaz a comparação dos classificadores com um teste por dia (walk-forward).

---

## Achados

### A1. f(X) e erro irredutível
- **Na direção, quase todo o erro é irredutível.** A curva estimada do retorno seguinte contra o desequilíbrio de agressão é plana em zero; o R² fora da amostra é ~0 na reta e na parábola e negativo no KNN.
- **Na intensidade, há uma parte redutível.** Só com o \|retorno\| atual, o R² fora da amostra é de ~9% no WDO e ~8% no WIN: minuto agitado tende a ser seguido de minuto agitado.
- **A relação na intensidade é quase linear e não achata nos extremos.** Nas médias por faixa de \|retorno\| atual, os dados acompanham a reta até o 0,1% de minutos mais agitados. O KNN com K=500 achata nessa faixa, porque nas bordas os vizinhos vêm todos de valores menores (**viés de borda**): no WIN, ele prevê 9 bps onde a média real é 21 bps. A parábola ganha pouco da reta (9,0% contra 8,9% no WDO; 8,3% contra 7,8% no WIN), e o KNN perde para a reta nos dois ativos (5,0% e 6,9%).
- *Limitação:* "irredutível" é relativo às features escolhidas. Outra informação, como o livro de ofertas, poderia tornar parte desse erro redutível.

![f(X) estimado para direção e intensidade](../figures/ch02_fx.png)

### A2. Dimensionalidade
- **A vizinhança deixa de ser local rapidamente.** O raio que contém 10% dos minutos é de 3% a 13% da distância típica entre dois minutos com 1 feature e passa de 58% (WIN) e 61% (WDO) com 9. Os dados reais sofrem um pouco menos que pontos uniformes num cubo (75% com 9 features), porque as features são correlacionadas.
- **Features inúteis prejudicam o KNN, não a regressão linear.** Com 50 features de ruído, o R² fora da amostra do KNN cai de 5,0% para 1,5% (WDO) e de 6,9% para 3,5% (WIN). O da regressão linear vai de 8,9% para 8,8% e de 7,8% para 7,5%: ela estima um coeficiente perto de zero para o ruído.

### A3. Flexibilidade e erro de teste
- **O erro de treino sempre cai com a flexibilidade** e chega a zero com K=1. Ele não serve para escolher o modelo.
- **Na direção, o melhor é o modelo mais rígido.** O ótimo é K=1.000 (WDO) e K=2.000 (WIN), com R² fora da amostra de ~0; com K=1, o R² é de −81% (WDO) e −101% (WIN).
- **Na intensidade, aparece o "U".** O ótimo é K=50 (WDO) e K=100 (WIN), com R² fora da amostra de 12,9% e 12,3%. A regressão linear com as mesmas 9 features chega a 15,7% (WDO) e 9,8% (WIN).

![Erro de treino e de teste conforme a flexibilidade](../figures/ch02_flexibilidade.png)

### A4. Viés e variância
Decomposição medida por simulação, em bps², com 200 conjuntos de treino de 2.000 minutos (WIN):
- **Sem sinal (direção):** o viés² é minúsculo em qualquer K, e o erro redutível é só variância. O melhor é o mais rígido: KNN com K=1.000 ou a regressão linear, ambos com 34,66, contra um erro irredutível de 34,62.
- **Sinal fraco e muito ruído (intensidade):** o "U" clássico. De K=1.000 para K=30, o viés² cai de 0,64 para 0,010 e a variância sobe de 0,02 para 0,60 (18 com K=1). A regressão linear fica ligeiramente melhor que o melhor KNN (18,26 contra 18,32).
- **Cenário hipotético de f ondulado e pouco ruído:** a flexibilidade compensa. O melhor KNN é o de K=10 (0,23), e a reta erra muito (1,34), quase tudo viés.
- **Nos casos reais, o erro irredutível (35 e 18) é de 100 a 1.000 vezes maior** que viés² + variância no melhor modelo (0,04 e 0,14). O limite do que um modelo pode melhorar é o erro irredutível.

![Viés², variância e erro redutível conforme a flexibilidade](../figures/ch02_vies_variancia.png)

### A5. Classificação
- **A referência é o melhor chute constante:** prever sempre a classe que erra menos no teste. Em três das quatro tarefas, é também a classe mais comum no treino. A exceção é "agitado" no WDO: as classes empatam no treino por construção (corte na mediana), o desempate apontaria "sempre calmo", e esse chute erraria 55,0% no teste, o que exageraria o ganho do KNN.
- **Direção (sobe, parado, cai):** o KNN erra 53,5% no WDO e 50,2% no WIN, contra 54,5% e 51,4% de prever sempre "sobe". As diferenças, de 1,0 e 1,1 ponto (~1,5 erro-padrão), foram obtidas com o melhor de 10 valores de K escolhido no teste, o que não é evidência de sinal.
- **Minuto agitado (\|retorno\| acima da mediana do treino):** o KNN erra 39,5% (WDO) e 38,6% (WIN), contra 45,0% e 48,3% de prever sempre "agitado", um ganho de 5,6 e 9,8 pontos. Pela fórmula que supõe minutos independentes, são 8 e 14 erros-padrão. O [cap. 4](ch04_classification.md) mostra que, sorteando pregões inteiros, o erro-padrão do ganho sobre o chute constante é de 2,3 a 2,8 pontos, 3 a 4 vezes o da fórmula; mesmo assim, o ganho do KNN fica acima de 2 erros-padrão (2,4 e 3,5).
- **O teste foi mais agitado que o treino:** 55% (WDO) e 52% (WIN) dos minutos do teste ficaram acima da mediana de agitação do treino. Com 22 pregões, o teste (11/11 a 19/11) tinha sido mais calmo: 39% a 41%.

### A6. Probabilidades e o classificador de Bayes
- **As probabilidades do KNN ordenam bem, e o nível acompanha o regime.** Da faixa de probabilidade mais baixa à mais alta, a fração de minutos de fato agitados vai de 35% a 72% no WDO e de 34% a 74% no WIN. Neste teste, mais agitado que o treino, o modelo subestima um pouco o risco: com probabilidade estimada de 0,32, 35% dos minutos do WDO foram agitados. Com 22 pregões, num teste mais calmo, só 19% tinham sido.
- **O KNN chega perto do mínimo possível.** Numa simulação em que a probabilidade verdadeira é conhecida, o erro de Bayes é de 42,1%, e o melhor KNN chega a 42,9%. A fronteira de decisão de Bayes é um \|retorno\| atual de 3,35 bps.

### A7. Interpretabilidade e estabilidade
- **Uma regressão linear legível perde pouco ou nada.** Com 9 features, ela ganha do KNN no WDO (15,7% contra 12,9%) e fica 2,5 pontos atrás no WIN (9,8% contra 12,3%). Só com as 3 defasagens de \|retorno\|, ela mantém 13,5% no WDO e 8,6% no WIN. Os coeficientes mostram que o \|retorno\| atual e os anteriores são o que mais importa e que a agitação cai ao longo do dia.
- **O ranking dos modelos muda com a amostra.** Com 20 pregões (treino até 09/11), o melhor KNN batia a reta por 2 pontos no WDO e 5 no WIN, e os R² da intensidade eram de 16% e 30%. Com 22, a vantagem do KNN sumiu no WDO e os R² caíram para 11% e 24%. Com 27, a reta passou a ganhar do KNN no WDO (15,7% contra 12,9%), e o R² do WIN caiu para 10–12%, abaixo do WDO pela primeira vez.

---

## Apêndice técnico

**Dados.** Barras de 1 minuto do pipeline (ver [nota do notebook 00](00_exploracao_wdo_win.md)). `src/dataset.py` concentra a preparação usada nos capítulos 2 a 4: `montar` (features e alvos de um ativo), `carregar` (todos os ativos) e `dividir` (treino e teste por data). No treino, 10.733 minutos de WDO e 10.632 de WIN; no teste, 4.496 e 4.447.

**Modelos e métodos.**

| Seção | Método | Detalhes |
|---|---|---|
| A1 | KNN 1D, regressão linear e quadrática | `KNeighborsRegressor`, `LinearRegression`, `PolynomialFeatures(2)` |
| A2 | Raio da vizinhança de 10% | `NearestNeighbors`, 300 pontos de consulta; ruído N(0, 1) |
| A3 | KNN com K de 1 a 2.000 | `StandardScaler` ajustado no treino + `KNeighborsRegressor` |
| A4 | Decomposição viés-variância | 200 repetições, treino de 2.000 minutos, 300 pontos fixos de avaliação |
| A5, A6 | KNN classificador e calibração | `KNeighborsClassifier`; probabilidade = fração de vizinhos agitados |
| A6 | Classificador de Bayes | probabilidade verdadeira = KNN com K=500; treino de 2.000 e teste de 200.000 rótulos simulados |
| A7 | Coeficientes padronizados | regressão linear sobre features padronizadas |

**Bibliotecas.** scikit-learn 1.9.1, pandas 2.3.3, numpy 2.5.5, matplotlib 3.11.2. Sementes fixas (`numpy.random.default_rng`) em todas as simulações.

**Verificações feitas.**
- Ao mover a preparação dos dados para `src/dataset.py`, todas as saídas do notebook ficaram idênticas às da versão anterior.
- A padronização e o limiar de "agitado" usam só o treino.
- As médias por faixa de \|retorno\| confirmam que o achatamento da curva do KNN nos extremos é viés de borda, não uma característica dos dados.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

# Cap. 2: Statistical Learning aplicado a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Treino de 20/10 a 19/11 (22 pregões) e teste de 23/11 a 04/12 (10 pregões). **Versão:** 05/12/2026. **Detalhamento e código:** [notebook do cap. 2](../notebooks/ch02_statistical_learning.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#aprendizado-estatístico-islp-cap-2).

---

## Perguntas respondidas

**1. A direção do próximo minuto é previsível com estas features?**
Não. O melhor modelo de regressão tem R² fora da amostra de 0,00% (WDO) e −0,07% (WIN), ou seja, empata com prever a média, e o classificador KNN não bate de forma confiável o chute de prever sempre a mesma classe ([A1](#a1-fx-e-erro-irredutível), [A3](#a3-flexibilidade-e-erro-de-teste) e [A5](#a5-classificação)).

**2. Um modelo mais flexível prevê melhor a intensidade do próximo minuto?**
Não necessariamente. No WDO, a regressão linear ganha do melhor KNN (14,2% contra 12,3% de R² fora da amostra). No WIN, o KNN fica à frente (12,3% contra 9,7%), mas com o K escolhido olhando o próprio teste ([A3](#a3-flexibilidade-e-erro-de-teste) e [A7](#a7-interpretabilidade-e-estabilidade)).

**3. Acrescentar features ajuda o KNN?**
Não. Com 9 features, a vizinhança que contém 10% dos minutos já cobre ~60% da distância típica entre dois minutos, e 50 features de ruído tiram metade ou mais do R² do KNN, contra quase nada da regressão linear ([A2](#a2-dimensionalidade)).

---

## Premissas

1. **Os mesmos dados nos capítulos 2 e 3.** Barras de 1 minuto do vencimento principal, com 9 features conhecidas no fechamento do minuto (retornos e \|retornos\| atuais e defasados, desequilíbrio de agressão, volume e horário) e dois alvos do minuto seguinte: a **direção** (retorno) e a **intensidade** (\|retorno\|), em bps. Defasagens e alvos não atravessam a noite nem pausas. A preparação está em `src/dataset.py`.
2. **Treino e teste são separados por data, nunca por sorteio.** Os primeiros 70% dos pregões vão para o treino. Sortear minutos colocaria o futuro no treino.
3. **Nada do teste entra no ajuste.** A padronização das features e o limiar de "minuto agitado" (a mediana do treino) são calculados só no treino.
4. **A medida de erro é relativa a não saber nada.** O MSE de cada modelo é dividido pelo de prever sempre a média do treino; 1 menos essa razão é o R² fora da amostra. Valores negativos indicam um modelo pior que a média.
5. **O K do KNN foi escolhido olhando o teste.** Isso deixa os resultados do KNN otimistas e favorece o KNN nas comparações com a regressão linear. *Testado:* no [cap. 5](ch05_resampling.md), com K escolhido por validação cruzada em blocos de pregões, o R² no teste é 12,3% (WDO) e 11,9% (WIN), contra 12,3% e 12,3%.
6. **As simulações usam um f hipotético construído com os dados reais.** Na decomposição viés-variância e no classificador de Bayes, o f "verdadeiro" é uma curva estimada nos dados (linear para a direção, KNN com K=500 para a intensidade), e o ruído são resíduos reais sorteados, independentes de X. Para a intensidade, essa curva achata nos extremos por viés de borda do KNN (A1), então ela é plausível, mas não é o f real.
7. **Uma única divisão treino/teste.** Os resultados dependem de quais pregões caíram no teste. *Testado:* com 20 e com 22 pregões, o ranking dos modelos era outro; com 27 e 32, é o mesmo (A7). O [cap. 4](ch04_classification.md) refaz a comparação dos classificadores com um teste por dia (walk-forward).

---

## Achados

### A1. f(X) e erro irredutível
- **Na direção, quase todo o erro é irredutível.** A curva estimada do retorno seguinte contra o desequilíbrio de agressão é plana em zero; o R² fora da amostra é ~0 na reta e na parábola e negativo no KNN.
- **Na intensidade, há uma parte redutível.** Só com o \|retorno\| atual, o R² fora da amostra é de ~6% nos dois ativos: minuto agitado tende a ser seguido de minuto agitado.
- **A relação na intensidade é quase linear e não achata nos extremos.** Nas médias por faixa de \|retorno\| atual, os dados acompanham a reta até o 0,1% de minutos mais agitados. O KNN com K=500 achata nessa faixa, porque nas bordas os vizinhos vêm todos de valores menores (**viés de borda**): no WIN, ele prevê 9 bps onde a média real é 22 bps. Reta e parábola ficam próximas (6,4% e 6,3% no WDO; 6,2% e 6,7% no WIN), e o KNN perde para a reta nos dois ativos (4,5% e 5,7%).
- *Limitação:* "irredutível" é relativo às features escolhidas. Outra informação, como o livro de ofertas, poderia tornar parte desse erro redutível.

![f(X) estimado para direção e intensidade](../figures/ch02_fx.png)

### A2. Dimensionalidade
- **A vizinhança deixa de ser local rapidamente.** O raio que contém 10% dos minutos é de 4% a 18% da distância típica entre dois minutos com 1 feature e passa de 58% (WIN) e 63% (WDO) com 9. Os dados reais sofrem um pouco menos que pontos uniformes num cubo (74% com 9 features), porque as features são correlacionadas.
- **Features inúteis prejudicam o KNN, não a regressão linear.** Com 50 features de ruído, o R² fora da amostra do KNN cai de 4,5% para 1,5% (WDO) e de 5,7% para 3,0% (WIN). O da regressão linear vai de 6,4% para 6,2% e de 6,2% para 5,9%: ela estima um coeficiente perto de zero para o ruído.

### A3. Flexibilidade e erro de teste
- **O erro de treino sempre cai com a flexibilidade** e chega a zero com K=1. Ele não serve para escolher o modelo.
- **Na direção, o melhor é o modelo mais rígido.** O ótimo é K=1.000 (WDO) e K=2.000 (WIN), com R² fora da amostra de ~0; com K=1, o R² é de −87% (WDO) e −98% (WIN).
- **Na intensidade, aparece o "U".** O ótimo é K=50 (WDO) e K=100 (WIN), com R² fora da amostra de 12,3% nos dois ativos. A regressão linear com as mesmas 9 features chega a 14,2% (WDO) e 9,7% (WIN).

![Erro de treino e de teste conforme a flexibilidade](../figures/ch02_flexibilidade.png)

### A4. Viés e variância
Decomposição medida por simulação, em bps², com 200 conjuntos de treino de 2.000 minutos (WIN):
- **Sem sinal (direção):** o viés² é minúsculo em qualquer K, e o erro redutível é só variância. O melhor é o mais rígido: KNN com K=1.000 ou a regressão linear, ambos com 32,62, contra um erro irredutível de 32,59.
- **Sinal fraco e muito ruído (intensidade):** o "U" clássico. De K=1.000 para K=30, o viés² cai de 0,58 para 0,014 e a variância sobe de 0,02 para 0,57 (17 com K=1). A regressão linear fica ligeiramente melhor que o melhor KNN (16,99 contra 17,11).
- **Cenário hipotético de f ondulado e pouco ruído:** a flexibilidade compensa. O melhor KNN é o de K=10 (0,21), e a reta erra muito (1,45), quase tudo viés.
- **Nos casos reais, o erro irredutível (33 e 17) é de 100 a 1.000 vezes maior** que viés² + variância no melhor modelo (0,04 e 0,09). O limite do que um modelo pode melhorar é o erro irredutível.

![Viés², variância e erro redutível conforme a flexibilidade](../figures/ch02_vies_variancia.png)

### A5. Classificação
- **A referência é o melhor chute constante:** prever sempre a classe que erra menos no teste. Só na direção do WDO ela é também a classe mais comum no treino. Em "agitado", as classes empatam no treino por construção (corte na mediana), o desempate apontaria "sempre calmo", e esse chute erraria 50,4% (WDO) e 52,3% (WIN); na direção do WIN, a classe mais comum do treino ("sobe") erraria 52,0%, contra 51,5% de "sempre cai". Usar a classe mais comum do treino exageraria o ganho do KNN.
- **Direção (sobe, parado, cai):** o KNN erra 54,1% no WDO e 50,7% no WIN, contra 55,0% de prever sempre "sobe" e 51,5% de prever sempre "cai". As diferenças, de 0,9 e 0,7 ponto (~1 erro-padrão), foram obtidas com o melhor de 10 valores de K escolhido no teste, o que não é evidência de sinal.
- **Minuto agitado (\|retorno\| acima da mediana do treino):** o KNN erra 38,5% (WDO) e 37,3% (WIN), contra 49,6% e 47,7% de prever sempre "agitado", um ganho de 11,1 e 10,5 pontos. Pela fórmula que supõe minutos independentes, são ~15 erros-padrão. O [cap. 4](ch04_classification.md) mostra que, sorteando pregões inteiros, o erro-padrão do ganho sobre o chute constante é de 3,2 (WDO) e 2,7 pontos (WIN), 4 a 5 vezes o da fórmula; mesmo assim, o ganho do KNN fica acima de 2 erros-padrão (3,5 e 4,0).
- **O teste teve agitação parecida com a do treino:** 50% (WDO) e 52% (WIN) dos minutos do teste ficaram acima da mediana de agitação do treino. Com 22 pregões, o teste (11/11 a 19/11) tinha sido mais calmo (39% a 41%); com 27, mais agitado (55% e 52%). Num teste com metade dos minutos agitados, nenhum chute constante erra menos de ~50%, e o ganho do KNN fica maior.

### A6. Probabilidades e o classificador de Bayes
- **As probabilidades do KNN ordenam bem, e o nível acompanha o regime.** Da faixa de probabilidade mais baixa à mais alta, a fração de minutos de fato agitados vai de 30% a 75% no WDO e de 35% a 75% no WIN. Neste teste, de agitação parecida com a do treino, o nível bate no WDO (com probabilidade estimada de 0,32, 30% dos minutos foram agitados), exceto na faixa mais alta, e fica um pouco abaixo no WIN. Com 22 pregões, num teste mais calmo, só 19% dos minutos do WDO com probabilidade de 0,32 tinham sido agitados.
- **O KNN chega perto do mínimo possível.** Numa simulação em que a probabilidade verdadeira é conhecida, o erro de Bayes é de 41,8%, e o melhor KNN chega a 42,6%. A fronteira de decisão de Bayes é um \|retorno\| atual de 3,25 bps.

### A7. Interpretabilidade e estabilidade
- **Uma regressão linear legível perde pouco ou nada.** Com 9 features, ela ganha do KNN no WDO (14,2% contra 12,3%) e fica 2,6 pontos atrás no WIN (9,7% contra 12,3%). Só com as 3 defasagens de \|retorno\|, ela mantém 11,8% no WDO e 8,3% no WIN. Os coeficientes mostram que o \|retorno\| atual e os anteriores são o que mais importa e que a agitação cai ao longo do dia.
- **O ranking dos modelos muda com a amostra.** Com 20 pregões (treino até 09/11), o melhor KNN batia a reta por 2 pontos no WDO e 5 no WIN, e os R² da intensidade eram de 16% e 30%. Com 22, a vantagem do KNN sumiu no WDO e os R² caíram para 11% e 24%. Com 27, a reta passou a ganhar do KNN no WDO (15,7% contra 12,9%), e o R² do WIN caiu para 10–12%, abaixo do WDO pela primeira vez. Com 32, essa ordem se manteve (no WDO, 14,2% contra 12,3%; no WIN, 9,7% contra 12,3%).

---

## Apêndice técnico

**Dados.** Barras de 1 minuto do pipeline (ver [nota do notebook 00](00_exploracao_wdo_win.md)). `src/dataset.py` concentra a preparação usada nos capítulos 2 a 5: `montar` (features e alvos de um ativo), `carregar` (todos os ativos) e `dividir` (treino e teste por data). No treino, 12.431 minutos de WDO e 12.315 de WIN; no teste, 5.628 e 5.554.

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

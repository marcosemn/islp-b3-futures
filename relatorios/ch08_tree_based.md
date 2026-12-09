# Cap. 8: Métodos baseados em árvores aplicados a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Todas as escolhas usam o treino (20/10 a 19/11, 22 pregões); o teste (23/11 a 04/12, 10 pregões) só confere. **Versão:** 09/12/2026. **Detalhamento e código:** [notebook do cap. 8](../notebooks/ch08_tree_based.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#métodos-baseados-em-árvores-islp-cap-8).

---

## Perguntas respondidas

**1. Árvores, sozinhas ou em conjunto, passam o HAR da amplitude na intensidade do minuto seguinte?**
Uma árvore só, não: podada, fica de 2,4 a 9,8 pontos de R² abaixo do HAR da amplitude linear. Conjuntos de árvores com folhas grandes empatam com ele ou passam por pouco no WDO: a floresta escolhida por blocos de pregões ganha 0,78 ponto (2,1 erros-padrão), e o boosting e o BART, 0,60 e 0,63 (até 1,2 erro-padrão); no WIN, nenhum passa. Dia a dia, os ganhos somem. O ganho mais regular vem de juntar o HAR com uma floresta ajustada nos resíduos dele ([A14](#a14-har-e-árvores-juntos-notebook-seção-14), [A1](#a1-árvores-de-regressão-e-poda-notebook-seção-1), [A4](#a4-bagging-e-random-forest-notebook-seção-4), [A6](#a6-boosting-e-dependência-parcial-notebook-seção-6), [A7](#a7-bart-notebook-seção-7) e [A8](#a8-comparação-no-teste-e-dia-a-dia-notebook-seção-8)).

**2. Os atalhos de validação do livro funcionam nestes dados?**
Não. O erro out-of-bag e a validação cruzada com minutos sorteados são otimistas em relação à validação por blocos de pregões (no WIN, a floresta tem 26,4% de R² out-of-bag, 21,5% por blocos e 16,4% no teste), e a parada antecipada do scikit-learn, que sorteia minutos, dá o pior boosting no teste do WIN. Na poda, a taxa de erro como critério corta demais, e, no WIN, cada esquema escolhe uma árvore diferente ([A1](#a1-árvores-de-regressão-e-poda-notebook-seção-1), [A2](#a2-árvores-de-classificação-notebook-seção-2), [A4](#a4-bagging-e-random-forest-notebook-seção-4) e [A6](#a6-boosting-e-dependência-parcial-notebook-seção-6)).

**3. O que as árvores usam?**
Quase só a intensidade recente, sobretudo as médias da amplitude do HAR. Embaralhar o grupo de intensidade custa de 17,5 a 20,0 pontos de R²; os outros grupos, menos de 1. As curvas do boosting são degraus que seguem a reta do HAR, e ele quase não usa o horário. Onde a relação é quase linear, como na amplitude, uma árvore perde para a reta ([A3](#a3-árvores--modelos-lineares-notebook-seção-3), [A5](#a5-importância-das-variáveis-notebook-seção-5) e [A6](#a6-boosting-e-dependência-parcial-notebook-seção-6)).

**4. As árvores ganham na volatilidade dos próximos 5 a 30 minutos?**
Em 5 minutos, a floresta ganha do HAR linear (+2,2 pontos no WDO, 2,6 erros-padrão). Em 15 e 30 minutos, no WIN, o horário curvo somado do cap. 7 tem os maiores ganhos (a diferença para a floresta fica em até 1,0 erro-padrão), e o boosting é instável, com erros grandes em poucos pregões ([A9](#a9-horizontes-notebook-seção-9)).

**5. Árvores dão probabilidades melhores de um minuto agitado ou extremo?**
Uma árvore só, não. A floresta (com a média das probabilidades das árvores) e o boosting têm log-loss e Brier menores que a logística do HAR nos quatro casos (até 3,5 erros-padrão), mas a AUC fica praticamente igual: as probabilidades melhoram, a ordenação não. O voto da maioria, no lugar da média, piora o log-loss em todos os casos ([A2](#a2-árvores-de-classificação-notebook-seção-2) e [A10](#a10-classificação-com-conjuntos-de-árvores-notebook-seção-10)).

**6. As árvores acham sinal na direção do próximo minuto?**
Não. O boosting escolhido por blocos fica numa única árvore, e a floresta tem R² negativo na validação e no teste ([A11](#a11-direção-notebook-seção-11)).

**7. O veredito muda com a QLIKE, a medida própria para volatilidade?**
Nos horizontes, pouco: a grande perda de R² do boosting no WIN em 30 minutos vira uma diferença sem significância, e só um boosting treinado para a própria QLIKE (com perda gama) ganha do HAR, em 5 minutos. No 1 minuto, muito: o R² premia prever a média do \|retorno\|, e a QLIKE, a raiz da média do seu quadrado, bem maior com caudas gordas (4,48 contra 3,14 bps no WDO); cada régua favorece um modelo diferente, e o veredito chega a se inverter ([A12](#a12-a-qlike-notebook-seção-12)).

**8. As árvores melhoram com mais pregões de treino?**
Sim, nos dois ativos: de 5 para 22 pregões, a vantagem delas sobre o HAR cresce (no WIN, a floresta vai de −0,95 a 0,00 ponto de R²). Com a amostra atual, elas mal o alcançam ([A13](#a13-curva-de-aprendizado-notebook-seção-13)).

**9. HAR e árvores juntos ganham do HAR?**
Sim, de forma regular: a floresta ajustada nos resíduos do HAR ganha dele em 9 de 10 pregões no 1 minuto do WDO (5,4 erros-padrão) e em todos os 10 nos horizontes do WIN (+7,4 pontos de R² em 30 minutos). Ali, empata com o horário curvo do cap. 7 ([A14](#a14-har-e-árvores-juntos-notebook-seção-14)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 a 7**, com 48 features: as 45 candidatas do cap. 6, as médias da amplitude do HAR da amplitude e o relógio de Nova York do cap. 7. O alvo principal é o \|retorno\| do minuto seguinte; também a volatilidade dos próximos 5, 15 e 30 minutos, o minuto agitado e o extremo (cap. 4) e a direção.
2. **Toda escolha usa só o treino.** Na poda, 10-fold com minutos sorteados (o do livro), 5-fold com blocos de pregões (o recomendado) e walk-forward; nas florestas, o erro out-of-bag (o do livro) e os blocos; no boosting, os minutos sorteados e os blocos. O R² de validação é a média do R² de cada fold.
3. **A árvore grande, antes da poda, cresce até as folhas terem 20 minutos.** O α é escolhido numa grade de 39 valores da sequência de poda do treino inteiro, mais a raiz (α = ∞). O α é o do scikit-learn, o do livro dividido pelo número de minutos.
4. **Florestas:** m de √p ≈ 6, p/3 = 16 ou p = 48 (bagging) e folhas de 5 a 200 minutos, com 100 árvores na escolha e 300 no modelo final. O tamanho das folhas não está no livro, que cresce as árvores até o fim; a curva por número de árvores mostra os dois casos.
5. **Boosting na versão por histogramas** (`HistGradientBoostingRegressor`): cada feature é agrupada em até 255 faixas, e cada folha tem pelo menos 20 minutos. λ de 0,01 ou 0,1, d de 1, 2 ou 4 divisões por árvore (d + 1 folhas) e B até 1.500 (λ = 0,01) ou 500 (λ = 0,1); na classificação, até 3.000 com λ = 0,01.
6. **BART com 50 árvores, 40 iterações descartadas e 40 usadas**, menos que as 200 árvores e 1.000 iterações do livro, para caber no tempo; sem escolha por validação.
7. **Importância por permutação** nos blocos de pregões da validação cruzada, com 2 repetições, para as 8 features mais importantes por impureza e para os grupos de features do cap. 6 (as médias da amplitude entram em intensidade, e o relógio de Nova York, em horário).
8. **Nos horizontes e na classificação, as configurações vêm da escolha do 1 minuto**; o número de árvores do boosting é escolhido de novo, por blocos, em cada alvo. O horário curvo somado usa os graus de liberdade escolhidos no cap. 7 (2 no WDO e 8 no WIN).
9. **Erros-padrão:** as diferenças no teste vêm com bootstrap por pregões do teste (cap. 5); o teste dia a dia, com o erro-padrão da média dos ganhos diários.
10. **QLIKE** como no cap. 6, $\log f + \sigma^2/f$, com piso de 0,1 bp na previsão. O boosting com perda gama é ajustado no quadrado do alvo (com o mesmo piso), com λ e d do 1 minuto e B escolhido por blocos pela QLIKE.
11. **Curva de aprendizado:** cada um dos 10 pregões do teste é previsto com os 5, 10, 15 ou 22 pregões imediatamente anteriores, que podem incluir pregões anteriores do próprio teste; as configurações são as do 1 minuto, sem nova escolha.
12. **HAR e árvores juntos:** em cada fold, o HAR é ajustado no pedaço de ajuste, e a floresta (m = √p, folhas de 50 a 1.000 minutos) ou o boosting (λ = 0,01, d = 1 ou 2), nos resíduos dele; as escolhas são por blocos de pregões.

---

## Achados

### A1. Árvores de regressão e poda (notebook, seção 1)
- **Uma árvore pequena mostra o que importa:** as duas dividem primeiro pelas médias recentes da amplitude (`amp_media_30` no WDO, `amp_media_5` no WIN). Com 6 folhas, o R² no teste é de 17,3% (WDO) e 13,0% (WIN).
- **Sem poda, a árvore não serve:** com 489 e 480 folhas, R² no teste de 1,9% e −0,2%.
- **Podada, fica abaixo do HAR da amplitude:** no WDO, os três esquemas escolhem 11 folhas (17,0% no teste, contra 19,4% do HAR). No WIN, minutos sorteados e walk-forward escolhem 12 folhas (13,6%), e os blocos de pregões, 2 (6,6%), contra 16,4% do HAR.
- **A regra de um erro-padrão escolhe a mesma árvore do mínimo** em todos os casos.

![Árvore de regressão com 6 folhas](../figures/ch08_arvore_pequena.png)

![R² conforme o tamanho da árvore podada](../figures/ch08_poda.png)

### A2. Árvores de classificação (notebook, seção 2)
- **A logística do HAR da amplitude tem AUC maior que todas as árvores** nos quatro casos (minuto agitado e extremo, nos dois ativos).
- **O erro de classificação como critério de poda corta demais com blocos de pregões:** no extremo, sobra só a raiz em três dos quatro casos (AUC de 0,5). Escolhido pelo log-loss, o α dá árvores de 5 a 12 folhas.
- **Gini e entropia dão resultados parecidos no teste.**

### A3. Árvores × modelos lineares (notebook, seção 3)
- **Na amplitude, onde a relação é quase linear, a árvore perde para a reta:** 11,7% contra 12,1% no teste do WDO e 11,3% contra 12,2% no WIN.
- **No horário do WIN, a árvore fica entre a reta e a spline** (6,9%, contra 6,4% e 7,3%), com um pico perto das 10h30, a hora da abertura de Nova York no horário de verão americano (cap. 7).

![Árvore, reta e spline com uma feature](../figures/ch08_arvores_lineares.png)

### A4. Bagging e random forest (notebook, seção 4)
- **As árvores crescidas até o fim, como no livro, perdem muito:** com folhas de 1 minuto e 200 árvores, o bagging tem 15,6% (WDO) e 12,4% (WIN) no teste, e o R² out-of-bag ainda sobe com o número de árvores. Com folhas de 20 minutos, 100 árvores bastam, e o teste vai a 20,2% e 16,5%.
- **A escolha:** o out-of-bag fica com m = √p e folhas de 20 minutos nos dois ativos; os blocos, com a mesma no WDO e com m = p/3 e folhas de 50 no WIN. O tamanho das folhas importa mais que m; na validação por blocos, o sorteio de m fica à frente do bagging: o bagging com folhas de 20 minutos fica em 19,9% e 20,3%, contra 20,4% e 21,5% com m = √p.
- **O out-of-bag é otimista:** para m = √p e folhas de 20 minutos, 21,5% contra 20,4% por blocos no WDO, e 26,4% contra 21,5% no WIN. Como o bootstrap comum, ele supõe minutos independentes.
- **Folhas maiores que 50 minutos pioram:** com 100 e 200 minutos, a validação por blocos cai para 19,8% e 19,2% no WDO e para 21,6% e 21,4% no WIN, contra 21,7% com 50; a escolha não está presa no limite da grade.

![R² out-of-bag e no teste conforme o número de árvores](../figures/ch08_floresta.png)

### A5. Importância das variáveis (notebook, seção 5)
- **Por impureza, as médias recentes da amplitude lideram:** `amp_media_5` e `amp_media_30` têm 9,1% e 8,8% da redução do RSS no WDO e 28,0% e 12,2% no WIN.
- **Por permutação de grupos, só a intensidade importa:** embaralhar as 14 features de intensidade derruba o R² de validação em 17,5 pontos (WDO) e 20,0 (WIN); os outros grupos, em menos de 1.
- **Feature por feature, as perdas são pequenas** (no máximo 1,2 ponto no WDO e 3,4 no WIN), porque as médias são muito correlacionadas e se substituem.

![Importância por impureza e por permutação de grupos](../figures/ch08_importancia.png)

### A6. Boosting e dependência parcial (notebook, seção 6)
- **Escolhas por blocos de pregões:** tocos (d = 1) com λ = 0,01 e 1.214 árvores no WDO (20,0% no teste); d = 2 com λ = 0,1 e 61 árvores no WIN (15,9%, abaixo dos 16,4% do HAR).
- **Os minutos sorteados são otimistas:** estimam 21,7% (WDO) e 24,5% (WIN), contra 20,6% e 20,8% dos blocos.
- **Parada antecipada:** a do scikit-learn, que sorteia 10% dos minutos para validar, dá o pior teste do WIN (14,7%); a versão que valida nos 5 últimos pregões do treino fica perto da escolha por blocos (20,1% e 15,8%).
- **Com λ = 0,1 e árvores de 4 divisões, o R² no teste cai a cada árvore depois das primeiras dezenas**, o sobreajuste com B que o livro descreve.
- **As curvas de dependência parcial são degraus que seguem a reta do HAR**, mais achatados, e a do horário é plana no WDO e quase plana no WIN.

![R² conforme o número de árvores no boosting](../figures/ch08_boosting.png)

![Dependência parcial no boosting escolhido por blocos](../figures/ch08_dependencia_parcial.png)

### A7. BART (notebook, seção 7)
- **Sem nenhuma escolha por validação, o BART chega a 20,0% (WDO) e 16,0% (WIN) no teste**, no nível da floresta e do boosting, com 50 árvores e 40 iterações.
- **As iterações dão uma faixa para cada previsão:** a de 90% tem, em média, 1,42 bp no WDO e 2,30 no WIN, menos que o erro absoluto médio de cada minuto (2,04 e 2,45 bps), e cresce junto com a previsão (correlação de 0,88 e 0,82). Ela mede a incerteza sobre o \|retorno\| esperado, não o ruído de cada minuto.

### A8. Comparação no teste e dia a dia (notebook, seção 8)
- **No WDO, os conjuntos com folhas grandes passam o HAR da amplitude por pouco:** a floresta escolhida por blocos por 0,78 ponto (2,1 erros-padrão, com erro menor em 9 de 10 pregões), o BART por 0,63 e o boosting por 0,60 (de 1,0 a 1,2 erro-padrão).
- **No WIN, nenhum passa:** de −0,53 a +0,15 ponto, menos de 1,3 erro-padrão.
- **Mínimos quadrados com as 48 features perdem do HAR** (−0,31 e −1,84 ponto).
- **Dia a dia, os ganhos somem:** do 10º pregão em diante, a floresta e o boosting ficam de −0,19 a +0,31 ponto do HAR, menos de 1,3 erro-padrão.

### A9. Horizontes (notebook, seção 9)
- **Em 5 minutos, a floresta ganha do HAR linear:** +2,2 pontos no WDO (2,6 erros-padrão, 9 de 10 pregões) e +0,9 no WIN (1,5 erro-padrão).
- **Em 15 e 30 minutos, no WIN, o horário curvo somado do cap. 7 tem os maiores ganhos** (+4,3 e +6,5 pontos sobre o HAR linear, contra +2,1 e +3,0 da floresta; a diferença entre os dois fica em até 1,0 erro-padrão).
- **O boosting é instável:** em 30 minutos, perde 6,2 pontos no WDO (2,4 erros-padrão) e 16,5 no WIN, embora no WIN erre menos que o HAR em 8 de 10 pregões.

### A10. Classificação com conjuntos de árvores (notebook, seção 10)
- **A floresta e o boosting têm log-loss e Brier menores que a logística nos quatro casos**, com diferenças de log-loss de 1,6 a 3,5 erros-padrão.
- **A AUC quase não muda** (a mais distante é a do boosting no extremo do WDO, 0,7732 contra 0,7796): log-loss menor com a AUC igual sugere probabilidades mais bem calibradas, e não uma ordenação melhor, como no GAM logístico do cap. 7.
- **Voto da maioria × média das probabilidades:** com folhas grandes, cada árvore dá uma probabilidade longe de 0 e de 1, e o voto joga essa informação fora: o log-loss piora em todos os casos (de 2,6 a 13,5 erros-padrão acima da logística), e, no extremo do WIN, a AUC cai de 0,8003 para 0,6614.

### A11. Direção (notebook, seção 11)
- **Nenhum sinal:** por blocos, o boosting fica numa única árvore (R² de 0,00% e −0,08% no teste); a floresta tem −0,73% e −1,34%, e mínimos quadrados com as 48 features, −1,48% e −2,67%.

### A12. A QLIKE (notebook, seção 12)
- **No 1 minuto, as duas réguas premiam previsões diferentes:** o R² premia prever a média do \|retorno\| (3,14 bps no teste do WDO), e a QLIKE, a raiz da média do seu quadrado (4,48 bps). Os modelos ajustados pelo erro quadrático preveem perto da primeira; o boosting com perda gama, perto da segunda (3,96 bps). Por isso ele reduz a QLIKE do WDO em 0,25 (14 erros-padrão) e tem R² de só 12,7%. Não é efeito dos minutos parados (11,1% no WDO): sem eles, a vantagem fica maior.
- **Nos horizontes, nenhum modelo ajustado pelo erro quadrático ganha do HAR em QLIKE por mais de 1,2 erro-padrão**, e a perda de 16,5 pontos de R² do boosting no WIN em 30 minutos vira uma diferença de QLIKE de 0,7 erro-padrão.
- **O boosting com perda gama ganha em 5 minutos nos dois ativos:** QLIKE 0,024 (WDO, 3,0 erros-padrão) e 0,028 (WIN, 3,6 erros-padrão) menor que a do HAR; em 15 e 30 minutos, empata.
- **No 1 minuto, a régua muda o veredito:** no WIN, o boosting perde do HAR em R² e ganha em QLIKE (3,2 erros-padrão); no WDO, o horário curvo do cap. 7 ganha um pouco em R² e perde em QLIKE em todos os 10 pregões.

### A13. Curva de aprendizado (notebook, seção 13)
- **A vantagem das árvores sobre o HAR cresce com o número de pregões de treino:** no WDO, a floresta vai de −0,29 ponto de R² com 5 pregões a +0,50 com 22, e o boosting, de −1,28 a +0,44; no WIN, a floresta vai de −0,95 a 0,00, e o boosting, de −2,92 a −0,57.
- **Os erros-padrão (de 0,31 a 1,12 ponto) são do tamanho dos ganhos:** a curva ainda sobe com 22 pregões, um indício, não uma conclusão, de que mais dados podem favorecer as árvores. Na QLIKE, a melhora é menos regular: no WIN, as árvores ficam piores que o HAR até 15 pregões e empatam com 22.

![Ganho das árvores sobre o HAR conforme o número de pregões de treino](../figures/ch08_aprendizado.png)

### A14. HAR e árvores juntos (notebook, seção 14)
- **A floresta nos resíduos do HAR ganha dele de forma regular:** no 1 minuto do WDO, +0,31 ponto de R² (5,4 erros-padrão, 9 de 10 pregões), contra +0,78 (2,1 erros-padrão) da floresta sozinha; no WIN, +0,44 (2,0 erros-padrão). A validação escolhe folhas de 200 minutos, maiores que as da floresta sozinha.
- **Nos horizontes do WIN, ganha do HAR linear em todos os 10 pregões:** +1,5, +3,9 e +7,4 pontos de R² em 5, 15 e 30 minutos (de 3,2 a 3,4 erros-padrão). Contra o horário curvo do cap. 7, a diferença é pequena e sem significância (de −0,5 a +0,9 ponto).
- **O boosting nos resíduos ajuda menos:** no WDO, praticamente não muda o HAR; no WIN, ganha de 0,7 a 3,8 pontos nos horizontes.

---

## Apêndice técnico

**Dados.** `src/dataset.py`: `carregar_ampliado()`, com `CANDIDATAS` (45 features) e `EXTRAS` (`amp_media_5`, `amp_media_30`, `minuto_ny`). No treino, 12.431 minutos de WDO e 12.315 de WIN; no teste, 5.628 e 5.554.

**Modelos e métodos.**

| Seção | Método | Implementação |
|---|---|---|
| A1 | Árvore de regressão e poda | `DecisionTreeRegressor` (folhas de pelo menos 20 minutos); poda pelo elo mais fraco em `src/arvores.py`, igual ao `ccp_alpha`; regra de um erro-padrão |
| A2 | Árvore de classificação | `DecisionTreeClassifier` com Gini e entropia; α pelo erro de classificação ou pelo log-loss |
| A3 | Árvores × modelos lineares | árvore podada por blocos, reta e spline natural com 6 graus de liberdade (`ISLP.transforms.NaturalSpline`), uma feature por vez |
| A4 | Bagging e random forest | `RandomForestRegressor` com `oob_score`; B de 50 a 200 na curva, 100 na escolha e 300 no modelo final |
| A5 | Importância | `feature_importances_` (impureza) e permutação de colunas e de grupos nos blocos de validação |
| A6 | Boosting | `HistGradientBoostingRegressor` com `max_leaf_nodes` = d + 1 e `staged_predict` para todos os B num ajuste; parada antecipada do scikit-learn e por tempo; `partial_dependence` |
| A7 | BART | `ISLP.bart.BART` com 50 árvores, 40 iterações descartadas e 40 usadas; faixa de 90% pelos percentis das iterações (`staged_predict`) |
| A8 | Comparação | R² no teste, erro-padrão por bootstrap de pregões, pregões com erro menor; teste dia a dia do 10º pregão em diante |
| A9 | Horizontes | alvos `vol_fwd_h` do cap. 6; horário curvo somado do cap. 7 |
| A10 | Classificação | `RandomForestClassifier` (média das probabilidades e voto da maioria das árvores) e `HistGradientBoostingClassifier`, B por blocos pelo log-loss |
| A11 | Direção | floresta, boosting de tocos e mínimos quadrados com as 48 features |
| A12 | QLIKE | QLIKE do cap. 6 com piso de 0,1 bp; `HistGradientBoostingRegressor(loss="gamma")` no quadrado do alvo, com B por blocos pela QLIKE |
| A13 | Curva de aprendizado | janelas dos 5, 10, 15 e 22 pregões anteriores a cada pregão do teste; floresta com 100 árvores e boosting com as escolhas do 1 minuto |
| A14 | HAR e árvores juntos | HAR por mínimos quadrados e floresta (m = √p, folhas de 50 a 1.000 minutos) ou boosting (λ = 0,01, d = 1 ou 2) nos resíduos, escolhidos por blocos |

**Bibliotecas.** ISLP 0.6.0, scikit-learn 1.9.1, statsmodels 0.15.0, joblib 1.6.0, numpy 2.5.5, pandas 2.3.3, matplotlib 3.11.2. Sementes fixas em todos os sorteios. Os folds da validação cruzada rodam em paralelo (`curva_cv(..., n_jobs=-1)`), com o mesmo resultado da versão sequencial.

**Verificações feitas.**
- A poda a partir de uma única árvore (`src/arvores.py`) dá as mesmas previsões e o mesmo número de folhas do `ccp_alpha` do scikit-learn, na regressão e na classificação com Gini e entropia (`tests/test_arvores.py`, e uma conferência no notebook).
- A validação cruzada em paralelo dá o mesmo resultado da sequencial (`tests/test_validacao.py`).
- O HAR da amplitude linear reproduz o R² no teste dos caps. 6 e 7 (19,36% e 16,39%).
- Todas as escolhas usam só o treino; no teste dia a dia, só os pregões anteriores ao previsto.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

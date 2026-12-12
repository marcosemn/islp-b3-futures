# Cap. 9: Máquinas de vetores de suporte aplicadas a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Todas as escolhas usam o treino (20/10 a 19/11, 22 pregões); o teste (23/11 a 04/12, 10 pregões) só confere. **Versão:** 12/12/2026. **Detalhamento e código:** [notebook do cap. 9](../notebooks/ch09_svm.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#máquinas-de-vetores-de-suporte-islp-cap-9).

---

## Perguntas respondidas

**1. Um SVM classifica os minutos agitados melhor que a regressão logística?**
Não; empata com ela. O SVM linear erra um pouco menos no teste (37,06% contra 37,67% no WDO; 36,55% contra 36,73% no WIN), com AUC um pouco menor (0,6755 contra 0,6773; 0,6765 contra 0,6796). Nenhum kernel ganha do linear, e com três classes o SVM também empata com a logística multinomial ([A2](#a2-o-classificador-de-vetores-de-suporte-notebook-seção-2), [A3](#a3-kernels-notebook-seção-3) e [A5](#a5-mais-de-duas-classes-notebook-seção-5)).

**2. O 5-fold com minutos sorteados, do lab do livro, escolhe o mesmo que os blocos de pregões?**
Nos kernels, não. Os minutos sorteados escolhem kernels flexíveis, o polinomial de grau 3 no WDO e o radial com γ = 10 no WIN, que erram 39,78% e 37,81% no teste, contra 36,63% e 35,38% estimados. Os blocos escolhem radiais suaves, com estimativas perto do teste. No SVM linear com as 48 features, os dois esquemas chegam ao mesmo C, mas só os blocos mostram quanto custa um C grande: no WDO, com C = 1, o erro por blocos é de 42,33%, e o dos minutos sorteados, de 37,04% ([A2](#a2-o-classificador-de-vetores-de-suporte-notebook-seção-2), [A3](#a3-kernels-notebook-seção-3) e [A4](#a4-curvas-roc-notebook-seção-4)).

**3. A perda hinge e a perda logística dão modelos diferentes?**
Com pouca penalidade, não: com as 4 features, os coeficientes do SVM e da logística têm correlação de 0,9996 (WDO) e 0,9865 (WIN), e os dois põem 96,5% e 98,6% dos minutos do teste na mesma classe. Com o C escolhido por blocos (0,00001), o SVM vira um classificador de médias, com coeficientes proporcionais à diferença entre as médias das duas classes; os coeficientes passam a diferir dos da logística, mas a ordem dos minutos continua quase a mesma (correlação de postos acima de 0,95) ([A2](#a2-o-classificador-de-vetores-de-suporte-notebook-seção-2) e [A6](#a6-perda-hinge-e-regressão-logística-notebook-seção-6)).

**4. A regressão por vetores de suporte prevê o \|retorno\| seguinte melhor que os mínimos quadrados?**
Depende da régua. A SVR fica entre os mínimos quadrados e a regressão pela mediana: no WDO, perde em R² (18,1% contra 19,4%) e ganha em erro absoluto médio (2,029 contra 2,054 bps) ([A7](#a7-regressão-por-vetores-de-suporte-notebook-seção-7)).

**5. Com 5% de minutos extremos, o SVM precisa de pesos por classe?**
Os pesos não mudam a ordenação, só o corte: no WIN, a AUC é de 0,8019 com e sem pesos, mas o SVM passa a marcar 84,0% dos extremos, com 40,9% dos minutos do teste marcados, contra 14,9% e 2,5% sem pesos. Usar pesos equivale a baixar o limiar de decisão ([A8](#a8-o-minuto-extremo-e-os-pesos-por-classe-notebook-seção-8)).

**6. Um SVM acha sinal na direção do próximo minuto?**
Não que sirva: nenhum erra menos que prever sempre "não sobe". No WDO, um SVM linear muito penalizado tem AUC de 0,5247 no teste (4,3 erros-padrão acima de 0,5), mas a mesma reta com C = 0,1 tem 0,4969 ([A9](#a9-direção-notebook-seção-9)).

**7. Convertidas em probabilidades, as pontuações do SVM passam as da logística e da floresta?**
Passam as da logística original só pela recalibração: no minuto agitado do WDO, os SVMs com Platt reduzem o log-loss em 0,0100 e 0,0119, e a própria logística, recalibrada do mesmo jeito, em 0,0092; contra ela, os SVMs ficam a no máximo 1,3 erro-padrão. A floresta do cap. 8 continua a melhor nos quatro casos ([A10](#a10-comparação-no-teste-notebook-seção-10)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 a 8.** O alvo principal é o minuto seguinte agitado (\|retorno\| acima da mediana do treino); também três classes de intensidade (tercis do treino), o minuto extremo (acima do percentil 95 do treino), a direção e, na regressão, o \|retorno\| seguinte.
2. **Dois conjuntos de features:** as 4 da logística dos caps. 4 e 7 (`amplitude`, `amp_media_5`, `amp_media_30` e `minuto`) e as 48 do cap. 8. Na regressão, as 3 do HAR da amplitude. As features são padronizadas dentro de cada pedaço de ajuste, porque a margem depende da escala.
3. **Toda escolha usa só o treino**, com o 5-fold de minutos sorteados (o do lab do livro) e o 5-fold de blocos de pregões (o recomendado). O critério é o erro de classificação no minuto agitado, como no lab; o acerto, nas três classes; a AUC, no minuto extremo, em que o erro premia não marcar nada; o R², na regressão.
4. **O C é o do scikit-learn**, que multiplica as violações da margem (o inverso do orçamento do livro), numa grade de 0,00001 a 1 no SVM linear.
5. **Kernels só com as 4 features e no minuto agitado:** radial com γ de 0,01 a 10 e C de 0,1 e 1; polinomial de graus 2 e 3 com C = 1. A grade é curta porque cada ajuste com kernel é muito mais lento que o linear.
6. **Probabilidades pelo escalonamento de Platt:** uma logística do rótulo na pontuação do SVM, ajustada com as pontuações fora da amostra dos 5 blocos de pregões do treino. No teste, a probabilidade é a média das probabilidades dos 5 modelos dos blocos, porque, com C pequeno, a escala da pontuação cresce com o número de minutos do ajuste.
7. **Erros-padrão** das diferenças no teste e da AUC por bootstrap de pregões inteiros do teste (cap. 5).

---

## Achados

### A1. Hiperplano e margem (notebook, seção 1)
- **Os minutos agitados não são separáveis:** com a média da amplitude dos últimos 5 minutos e o horário, nenhuma reta separa as classes, e só a margem suave tem solução. O melhor hiperplano erra de 37,6% a 37,9% do treino no WDO e de 35,8% a 36,0% no WIN.
- **Quase todos os minutos são vetores de suporte:** de 78,7% a 86,8% do treino.
- **O C muda pouco:** de 0,001 para 0,1, a margem do WDO encolhe de 2,71 para 2,21 desvios-padrão; de 0,1 para 10, quase nada muda. O erro no teste fica perto do erro no treino.
- **A fronteira é inclinada:** quanto mais tarde no pregão, maior a amplitude recente que o SVM exige para prever um minuto agitado.

![Margem do SVM linear com duas features](../figures/ch09_margem.png)

### A2. O classificador de vetores de suporte (notebook, seção 2)
- **O SVM linear empata com a logística:** com as 4 features, erro no teste de 37,06% contra 37,67% (WDO) e de 36,55% contra 36,73% (WIN); AUC de 0,6755 contra 0,6773 e de 0,6765 contra 0,6796. Com as 48 features, erra mais no WDO (37,67% contra 37,08%) e menos no WIN (36,24% contra 36,48%).
- **Com as 48 features, a validação por blocos pune o C grande, e a de minutos sorteados quase não:** no WDO, o erro por blocos vai de 36,81% (C = 0,00001) a 42,33% (C = 1); com minutos sorteados, de 36,79% a 37,04%.
- **Com C mínimo, o SVM vira um classificador de médias:** todos os minutos ficam dentro da margem, e os coeficientes ficam proporcionais à diferença entre as médias das features padronizadas nas duas classes (correlação de 1,0000 com as 4 features e de 0,99 com as 48). É uma LDA que ignora as correlações entre as features, e é o que a validação por blocos escolhe com as 48.

![Erro de validação do SVM linear conforme C](../figures/ch09_custo.png)

### A3. Kernels (notebook, seção 3)
- **Nenhum kernel ganha do SVM linear:** os blocos escolhem radiais suaves (γ = 0,01 no WDO e 0,1 no WIN), com erro no teste de 37,62% e 36,57% e AUC de 0,6748 e 0,6769, contra 37,06% e 36,55% e 0,6755 e 0,6765 do linear.
- **Os minutos sorteados escolhem kernels flexíveis, que vão pior no teste:** o polinomial de grau 3 no WDO (39,78% no teste, contra 36,63% estimados) e o radial com γ = 10 no WIN (37,81%, contra 35,38%). Com minutos sorteados, os vizinhos no tempo de cada minuto de validação estão no ajuste, e um kernel local aproveita essa proximidade.
- **Quanto maior o γ, menor a AUC de validação:** por blocos, com C = 1, de 0,665 a 0,619 no WDO e de 0,687 a 0,645 no WIN.

### A4. Curvas ROC (notebook, seção 4)
- **Como no livro, o γ grande é o melhor no treino e o pior no teste:** com γ = 10, AUC de 0,7877 no treino e 0,6017 no teste (WDO), e de 0,7766 e 0,6477 (WIN). O linear e o radial com γ = 0,01 perdem bem menos (no WDO, de 0,6829 e 0,6841 para 0,6755 e 0,6685).

![Curvas ROC no treino e no teste](../figures/ch09_roc.png)

### A5. Mais de duas classes (notebook, seção 5)
- **Um contra um empata com a logística multinomial:** 47,30% de acerto contra 47,67% no WDO e 45,05% contra 44,67% no WIN.
- **Um contra todos oscila:** é o pior no WDO (42,59%), por marcar agitado demais, e o melhor no WIN (45,41%).
- **A classe do meio quase nunca é prevista:** de 2,68% a 12,85% de acerto entre os minutos normais.

### A6. Perda hinge e regressão logística (notebook, seção 6)
- **Com pouca penalidade (C = 0,1), SVM e logística são quase o mesmo modelo:** com as 4 features, correlação entre os coeficientes de 0,9996 (WDO) e 0,9865 (WIN), e 96,5% e 98,6% dos minutos do teste na mesma classe. Só de 19,3% a 23,7% dos minutos do treino ficam com perda hinge zero.
- **Com o C dos blocos, os coeficientes divergem, mas a ordem não:** a correlação com os coeficientes da logística cai para 0,10 a 0,83, e a correlação de postos das pontuações no teste segue acima de 0,95.

![Perda hinge e perda logística](../figures/ch09_perdas.png)

### A7. Regressão por vetores de suporte (notebook, seção 7)
- **A SVR fica entre os mínimos quadrados e a regressão pela mediana em tudo:** no WDO, R² de 18,1% (entre 19,4% e 15,7%), erro absoluto médio de 2,029 bps (entre 2,054 e 1,989) e previsão média de 2,891 bps (entre 3,112 e 2,505). No WIN, R² de 14,9%, entre 16,4% e 12,4%.
- **O motivo é a cauda do alvo:** no teste do WDO, o \|retorno\| tem média de 3,138 bps e mediana de 1,816. A perda quadrática persegue a média; a absoluta, a mediana; a da SVR, que não cobra os erros de até ε = 2 bps e cobra os maiores linearmente, fica entre as duas.

### A8. O minuto extremo e os pesos por classe (notebook, seção 8)
- **Os pesos não mudam a ordenação:** a AUC é praticamente a mesma com e sem pesos (0,8019 nos dois no WIN) e praticamente igual à da logística (0,7777 no WDO e 0,8013 no WIN).
- **Mudam quantos minutos o SVM marca:** no WDO, 25,3% dos extremos sem pesos, com 7,7% dos minutos marcados, e 86,0% com pesos, com 50,7%; a logística, com o corte em 0,5, marca 7,9% dos extremos. Com pesos, o erro de classificação sobe para 43,9% (WDO) e 37,7% (WIN), quase todo de falsos alarmes.
- **Em probabilidade, quase nada muda:** depois do Platt, log-loss de 0,2760 a 0,2768 no WDO e de 0,1639 a 0,1665 no WIN, contra 0,2747 e 0,1636 da logística.

### A9. Direção (notebook, seção 9)
- **Nenhum SVM erra menos que prever sempre "não sobe":** erro no teste de 44,95% a 45,54% no WDO e de 48,51% a 49,75% no WIN, contra 44,95% e 47,98% de minutos de alta.
- **No WIN, AUC de 0,5014 a 0,5093**, a menos de 1,2 erro-padrão de 0,5.
- **No WDO, o SVM linear com C = 0,001 tem AUC de 0,5247** (4,3 erros-padrão acima de 0,5), mas a mesma reta com C = 0,1 tem 0,4969: uma ordenação fraca e frágil, que não vira acerto.

### A10. Comparação no teste (notebook, seção 10)
- **No minuto agitado do WDO, o ganho dos SVMs é o da recalibração:** contra a logística do HAR, o SVM linear e o kernel reduzem o log-loss em 0,0100 e 0,0119 (3,4 e 2,8 erros-padrão), e a logística com o horário, recalibrada com Platt nos blocos, em 0,0092 (3,5 erros-padrão). Contra a recalibrada, os SVMs ficam a 0,8 e 1,3 erro-padrão. A recalibração não muda a ordem dos minutos (AUC de 0,6774, contra 0,6773).
- **No WIN, a recalibração não muda nada no minuto agitado** (−0,0037 com ou sem ela), e os SVMs ficam a 0,7 e 0,4 erro-padrão da logística recalibrada.
- **No minuto extremo, recalibrar não ajuda:** no WIN, a logística com o horário ganha 0,0013 da logística do HAR (5,5 erros-padrão) e, recalibrada, perde 0,0014 (4,7 erros-padrão); o SVM com pesos fica no nível da recalibrada.
- **A floresta do cap. 8 é a melhor nos quatro casos:** contra a logística recalibrada, ganha de 1,6 a 3,2 erros-padrão.

---

## Apêndice técnico

**Dados.** `src/dataset.py`: `carregar_ampliado()`, com `CANDIDATAS` (45 features), `EXTRAS` (`amp_media_5`, `amp_media_30`, `minuto_ny`) e `HAR_AMP`. No treino, 12.431 minutos de WDO e 12.315 de WIN; no teste, 5.628 e 5.554.

**Modelos e métodos.**

| Seção | Método | Implementação |
|---|---|---|
| A1 | Hiperplano e margem | `SVC(kernel="linear")` (libsvm, exato) com 2 features padronizadas e C de 0,001, 0,1 e 10; largura da margem 2/‖β‖ |
| A2 | Classificador de vetores de suporte | `LinearSVC(loss="hinge", dual=True)` (liblinear, com o intercepto penalizado) depois de `StandardScaler`; C pelo erro de classificação |
| A3 | Kernels | `SVC(kernel="rbf")` com γ de 0,01 a 10 e C de 0,1 e 1; `SVC(kernel="poly", coef0=1, gamma="scale")` de graus 2 e 3, com C = 1 |
| A4 | Curvas ROC | `roc_curve` e `roc_auc_score` na `decision_function`, no treino e no teste |
| A5 | Mais de duas classes | `SVC(kernel="linear")` (um contra um), `LinearSVC` (um contra todos) e `LogisticRegression` multinomial; C pelo acerto nos blocos |
| A6 | Hinge e logística | coeficientes nas features padronizadas; correlação de Pearson (coeficientes) e de Spearman (pontuações) |
| A7 | SVR | `LinearSVR(loss="epsilon_insensitive")`, com ε de 0 a 3 bps e C de 0,001 a 1, pelo R² nos blocos; `statsmodels` `OLS` e `QuantReg(q=0.5)` |
| A8 | Minuto extremo | `LinearSVC` com e sem `class_weight="balanced"`; C pela AUC nos blocos |
| A9 | Direção | 48 features; SVM linear (C de 0,001 e 0,1) e radial (γ = 0,01, C = 1); erro-padrão da AUC por bootstrap de pregões |
| A10 | Comparação | Platt nas pontuações fora da amostra dos blocos, com a média das probabilidades dos 5 modelos dos blocos no teste; logística recalibrada do mesmo jeito como controle; floresta do cap. 8 (`RandomForestClassifier` com 200 árvores); diferença de log-loss por minuto com bootstrap de pregões |

**Bibliotecas.** ISLP 0.6.0, scikit-learn 1.9.1, statsmodels 0.15.0, joblib 1.6.0, numpy 2.5.5, pandas 2.3.3, matplotlib 3.11.2. Sementes fixas em todos os sorteios. Os ajustes da validação cruzada rodam em paralelo (`joblib`), um por fold e configuração.

**Verificações feitas.**
- Com C = 0,00001, os coeficientes do SVM linear com as 4 features têm correlação de 1,0000 com a diferença entre as médias das duas classes, como prevê a solução de forma fechada quando todos os minutos ficam dentro da margem.
- O HAR da amplitude por mínimos quadrados reproduz o R² no teste dos caps. 6 a 8 (19,36% no WDO e 16,39% no WIN).
- Todas as escolhas usam só o treino; o teste só entra nas tabelas de resultado.
- O notebook roda sem avisos nas saídas. Com as 48 features e C = 1, o otimizador do `LinearSVC` pode atingir o limite de iterações (`max_iter`) sem convergir; esse C nunca é escolhido, e os avisos de convergência são silenciados, também nos processos paralelos.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

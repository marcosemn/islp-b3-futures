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
Não que sirva: nenhum erra menos que prever sempre "não sobe". No WDO, um SVM linear muito penalizado tem AUC de 0,5247 no teste (4,3 erros-padrão acima de 0,5); com C = 0,1, o SVM degenera e põe todos os minutos em "não sobe" ([A9](#a9-direção-notebook-seção-9) e [A11](#a11-o-sinal-de-direção-do-wdo-notebook-seção-11)).

**7. Convertidas em probabilidades, as pontuações do SVM passam as da logística e da floresta?**
Passam as da logística original só pela recalibração: no minuto agitado do WDO, os SVMs com Platt reduzem o log-loss em 0,0100 e 0,0119, e a própria logística, recalibrada do mesmo jeito, em 0,0092; contra ela, os SVMs ficam a no máximo 1,3 erro-padrão. A floresta do cap. 8 continua a melhor nos quatro casos ([A10](#a10-comparação-no-teste-notebook-seção-10)).

**8. De onde vem a ordenação de direção do WDO, e quanto ela vale?**
Em boa parte, de prever se o preço se move, e não para onde: no alvo de direção, os minutos sem variação contam como "não sobe", e, entre os minutos com variação, a AUC do SVM cai de 0,5247 para 0,5119, a 1,8 erro-padrão de 0,5. O que sobra de direção é a reversão do retorno (o grupo do retorno com sinal mantém 0,5181), e ela não vale nada em preço: a diferença de retorno entre os quintis extremos da pontuação é de 0,034 bps, contra 0,878 bps de um tick ([A11](#a11-o-sinal-de-direção-do-wdo-notebook-seção-11)).

**9. O SVM ganha de uma logística com penalidade ridge bem escolhida?**
Não; os três modelos empatam. Com a penalidade máxima, a ridge chega à mesma direção que o SVM, mas a validação por blocos escolhe penalidades moderadas; no teste, a AUC vai de 0,6743 a 0,6774 no WDO, e nenhuma diferença de erro para o SVM passa de 2,1 erros-padrão ([A12](#a12-svm-ou-penalidade-notebook-seção-12)).

**10. Que recalibração das probabilidades funciona?**
Depende do erro a corrigir, e nenhuma ganha sempre. No minuto agitado do WDO, em que o teste foi mais calmo que o previsto, o nível do pregão anterior é a melhor para os três modelos (de 2,8 a 6,5 erros-padrão); no minuto extremo, a isotônica corrige a forma das logísticas; Platt pode piorar muito quando a inclinação do treino não se repete (7,0 erros-padrão no minuto extremo do WIN) ([A13](#a13-recalibração-notebook-seção-13)).

**11. Um kernel radial com as 48 features chega à floresta?**
Não. A aproximação de Nyström reproduz o kernel exato, mas, com as 48 features, a AUC do WDO cai para 0,6578, e o log-loss fica 0,0058 acima do da floresta (2,7 erros-padrão) ([A14](#a14-kernel-radial-com-as-48-features-notebook-seção-14)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 a 8.** O alvo principal é o minuto seguinte agitado (\|retorno\| acima da mediana do treino); também três classes de intensidade (tercis do treino), o minuto extremo (acima do percentil 95 do treino), a direção e, na regressão, o \|retorno\| seguinte.
2. **Dois conjuntos de features:** as 4 da logística dos caps. 4 e 7 (`amplitude`, `amp_media_5`, `amp_media_30` e `minuto`) e as 48 do cap. 8. Na regressão, as 3 do HAR da amplitude. As features são padronizadas dentro de cada pedaço de ajuste, porque a margem depende da escala.
3. **Toda escolha usa só o treino**, com o 5-fold de minutos sorteados (o do lab do livro) e o 5-fold de blocos de pregões (o recomendado). O critério é o erro de classificação no minuto agitado, como no lab; o acerto, nas três classes; a AUC, no minuto extremo, em que o erro premia não marcar nada; o R², na regressão.
4. **O C é o do scikit-learn**, que multiplica as violações da margem (o inverso do orçamento do livro), numa grade de 0,00001 a 1 no SVM linear.
5. **Kernels só com as 4 features e no minuto agitado:** radial com γ de 0,01 a 10 e C de 0,1 e 1; polinomial de graus 2 e 3 com C = 1. A grade é curta porque cada ajuste com kernel é muito mais lento que o linear.
6. **Probabilidades pelo escalonamento de Platt:** uma logística do rótulo na pontuação do SVM, ajustada com as pontuações fora da amostra dos 5 blocos de pregões do treino. No teste, a probabilidade é a média das probabilidades dos 5 modelos dos blocos, porque, com C pequeno, a escala da pontuação cresce com o número de minutos do ajuste.
7. **Erros-padrão** das diferenças no teste e da AUC por bootstrap de pregões inteiros do teste (cap. 5). Quando várias AUCs são testadas juntas contra 0,5, o p-valor vem com a correção de Bonferroni.
8. **No alvo de direção, um minuto sem variação conta como "não sobe".** São 15,23% dos minutos do treino no WDO e 3,44% no WIN.
9. **Recalibrações só com informação disponível:** Platt e a isotônica são ajustadas nas probabilidades fora da amostra dos blocos de pregões do treino; o nível do pregão anterior usa só os rótulos de pregões já encerrados.
10. **Kernel com as 48 features pela aproximação de Nyström**, com 500 minutos do treino sorteados com semente fixa.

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
- **No WDO, o SVM linear com C = 0,001 tem AUC de 0,5247** (4,3 erros-padrão acima de 0,5), uma ordenação fraca, que não vira acerto. Com C = 0,1, a AUC é de 0,4969, mas o SVM degenerou ([A11](#a11-o-sinal-de-direção-do-wdo-notebook-seção-11)).

### A10. Comparação no teste (notebook, seção 10)
- **No minuto agitado do WDO, o ganho dos SVMs é o da recalibração:** contra a logística do HAR, o SVM linear e o kernel reduzem o log-loss em 0,0100 e 0,0119 (3,4 e 2,8 erros-padrão), e a logística com o horário, recalibrada com Platt nos blocos, em 0,0092 (3,5 erros-padrão). Contra a recalibrada, os SVMs ficam a 0,8 e 1,3 erro-padrão. A recalibração não muda a ordem dos minutos (AUC de 0,6774, contra 0,6773).
- **No WIN, a recalibração não muda nada no minuto agitado** (−0,0037 com ou sem ela), e os SVMs ficam a 0,7 e 0,4 erro-padrão da logística recalibrada.
- **No minuto extremo, recalibrar não ajuda:** no WIN, a logística com o horário ganha 0,0013 da logística do HAR (5,5 erros-padrão) e, recalibrada, perde 0,0014 (4,7 erros-padrão); o SVM com pesos fica no nível da recalibrada.
- **A floresta do cap. 8 é a melhor nos quatro casos:** contra a logística recalibrada, ganha de 1,6 a 3,2 erros-padrão.

### A11. O sinal de direção do WDO (notebook, seção 11)
- **Com C de 0,01 para cima, o SVM de direção do WDO degenera:** a norma dos coeficientes vai a zero, o intercepto vai a −1, e nenhum minuto do teste é previsto como alta. No treino, só 43,27% dos minutos são de alta, porque os 15,23% sem variação contam como "não sobe". Com β = 0 e intercepto −1, os minutos de "não sobe" ficam sobre a margem, sem perda hinge, e inclinar a fronteira custa mais do que rende. Com C pequeno, o intercepto penalizado não chega a −1 (−0,0167 e −0,1668, na proporção do C), e o SVM fica no classificador de médias. No WIN (49,02% de altas e 3,44% sem variação), não há degeneração.
- **O C = 0,001 também seria a escolha por blocos pela AUC** (0,5473, a maior do caminho do C).
- **Boa parte da ordenação é prever se o preço se move:** entre os minutos com variação, a AUC cai de 0,5247 para 0,5119 (1,8 erro-padrão acima de 0,5), e a AUC do alvo "o preço se move" é de 0,5691. Os grupos de intensidade e de atividade são os que melhor preveem o movimento (0,6014 e 0,6012 nesse alvo). Na logística com as 48 features, a queda é de 0,5188 para 0,5024.
- **O que sobra de direção é a reversão do retorno:** o maior coeficiente é o do retorno do minuto (−0,1483), com a diferença das médias padronizadas estável do treino para o teste (−0,0987 e −0,0872). Sozinho, o grupo do retorno com sinal tem AUC de 0,5191 (2,8 erros-padrão; p-valor de 0,042 com Bonferroni sobre 16 testes) e mantém 0,5181 entre os minutos com variação (2,4 erros-padrão): é o *bid-ask bounce* do cap. 4.
- **No WIN, o padrão do treino some no teste:** a diferença das médias do fluxo, de −0,0778 no treino, vai a 0,0051 no teste; nenhum grupo passa de 2,0 erros-padrão.
- **Estável, mas sem valor em preço:** no WDO, a AUC fica acima de 0,5 em 9 dos 10 pregões do teste, mas a diferença de retorno médio entre os quintis extremos da pontuação é de 0,034 bps, contra 0,878 bps de um tick.

### A12. SVM ou penalidade (notebook, seção 12)
- **Com a penalidade máxima, a ridge chega à direção do SVM:** com C = 0,000001, a correlação dos coeficientes com a diferença das médias é de 1,000 nos quatro casos. Mas o erro de validação ali vai de 50,11% a 55,79%: o scikit-learn não penaliza o intercepto da logística, e, com os coeficientes quase zerados, quase todos os minutos caem na classe mais frequente do treino de cada dobra. O `LinearSVC` penaliza o intercepto junto, e o seu limite classifica pela diferença das médias.
- **A validação escolhe penalidades moderadas:** C = 0,01 com as 4 features, C = 1 com as 48 no WDO e C = 0,001 no WIN.
- **No teste, SVM, ridge e logística sem penalidade empatam:** AUC de 0,6743 a 0,6774 no WDO e de 0,6765 a 0,6816 no WIN; nenhuma diferença de erro para o SVM passa de 2,1 erros-padrão.
- **Coeficientes diferentes, mesma ordem:** com as 48 features no WDO, a correlação entre os coeficientes da ridge e os do SVM é de 0,1091, com a mesma AUC (0,6745 contra 0,6747). As features são redundantes, e muitas combinações delas ordenam os minutos do mesmo jeito.

### A13. Recalibração (notebook, seção 13)
- **No minuto agitado do WDO, o nível do pregão anterior é a melhor recalibração:** o log-loss cai de 0,6666 para 0,6514 na logística do HAR (6,5 erros-padrão), de 0,6636 para 0,6504 na logística com o horário (5,0) e de 0,6522 para 0,6451 na floresta (2,8). Sem recalibração, a frequência observada fica abaixo da prevista em todos os decis: o teste foi mais calmo do que os modelos esperavam.
- **Platt só ajuda quando a inclinação do treino se repete no teste:** no minuto agitado do WDO, as logísticas têm inclinação de calibração de 0,86 e 0,85 fora da dobra e de 0,77 e 0,77 no teste, e Platt melhora 3,2 e 3,0 erros-padrão. No minuto extremo do WIN, 0,66 e 0,70 fora da dobra e 1,09 e 1,08 no teste: Platt encolhe probabilidades que já eram tímidas e piora 6,2 e 7,0 erros-padrão.
- **A isotônica corrige a forma:** é a única que melhora as logísticas no minuto extremo dos dois ativos (de 2,1 a 3,1 erros-padrão) e leva a logística do HAR no minuto agitado do WIN de 0,6496 para 0,6418 (4,0 erros-padrão), no nível da floresta (0,6425). Piora a floresta no minuto agitado do WDO (3,7 erros-padrão).
- **A floresta já sai quase calibrada:** inclinação de 0,87 a 1,00 no teste.
- **No WIN, em que o nível já está certo, corrigi-lo pelo pregão anterior piora pouco** (no máximo 1,5 erro-padrão).

![Diagrama de calibração no teste, com e sem recalibração](../figures/ch09_calibracao.png)

### A14. Kernel radial com as 48 features (notebook, seção 14)
- **A aproximação de Nyström, com 500 componentes, reproduz o kernel exato:** com as 4 features, correlação de 1,0 com a pontuação do `SVC` da seção 3 e a mesma AUC (0,6748 no WDO).
- **Com as 48 features, o kernel radial não melhora:** no WDO, a validação por blocos dá 38,10% de erro, acima dos 37,77% do radial com 4 features; no teste, a AUC cai para 0,6578, e o log-loss fica 0,0058 acima do da floresta (2,7 erros-padrão). No WIN, o log-loss (0,6434) fica a 0,7 erro-padrão do da floresta.
- **O motivo é a maldição da dimensionalidade:** o kernel radial pesa todas as features padronizadas por igual na distância entre dois minutos, e as pouco informativas dominam; a floresta escolhe uma feature em cada divisão.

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
| A11 | Sinal de direção | `LinearSVC` com C de 0,00001 a 0,1 e as 48 features; AUC por blocos e no teste; logística sem penalidade por grupo de features (`GRUPOS` de `src/dataset.py`); AUC só com os minutos com variação e do alvo "o preço se move"; Bonferroni sobre as 16 AUCs (`scipy.stats.norm`); retorno médio por quintil (`pd.qcut`) |
| A12 | SVM ou penalidade | `LogisticRegression` (penalidade ℓ2, intercepto não penalizado) com C de 0,000001 a 100, pelo erro nos blocos; correlação dos coeficientes com a diferença das médias; diferença de erro por minuto com bootstrap de pregões |
| A13 | Recalibração | Platt (`LogisticRegression` no logit) e isotônica (`IsotonicRegression`) nas probabilidades fora da amostra dos blocos, com a média dos 5 modelos no teste; nível do pregão anterior por `scipy.optimize.brentq` no deslocamento do logit; inclinação de calibração fora da dobra e no teste |
| A14 | Kernel aproximado | `Nystroem(kernel="rbf", n_components=500)` seguido de `LinearSVC(loss="hinge")`, com γ de 0,001 a 0,1 e C de 0,001 a 1 pelo erro nos blocos; Platt como nas seções 2 e 3 |

**Bibliotecas.** ISLP 0.6.0, scikit-learn 1.9.1, statsmodels 0.15.0, scipy 1.16.3, joblib 1.6.0, numpy 2.5.5, pandas 2.3.3, matplotlib 3.11.2. Sementes fixas em todos os sorteios. Os ajustes da validação cruzada rodam em paralelo (`joblib`), um por fold e configuração.

**Verificações feitas.**
- Com C = 0,00001, os coeficientes do SVM linear com as 4 features têm correlação de 1,0000 com a diferença entre as médias das duas classes, como prevê a solução de forma fechada quando todos os minutos ficam dentro da margem.
- No SVM de direção do WDO com C de 0,00001 e 0,0001, o intercepto (−0,0167 e −0,1668) cresce na proporção do C, como prevê a mesma solução de forma fechada, em que o intercepto penalizado é C vezes a diferença entre o número de minutos das duas classes.
- A aproximação de Nyström com as 4 features reproduz o kernel exato da seção 3 (correlação de 1,0 entre as pontuações no teste).
- As escolhas da logística ridge (C de 0,000001 a 100) e do kernel aproximado (γ de 0,001 a 0,1 e C de 0,001 a 1) ficam no interior das grades.
- O HAR da amplitude por mínimos quadrados reproduz o R² no teste dos caps. 6 a 8 (19,36% no WDO e 16,39% no WIN).
- Todas as escolhas usam só o treino; o teste só entra nas tabelas de resultado.
- O notebook roda sem avisos nas saídas. Com as 48 features e C = 1, o otimizador do `LinearSVC` pode atingir o limite de iterações (`max_iter`) sem convergir; esse C nunca é escolhido, e os avisos de convergência são silenciados, também nos processos paralelos.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

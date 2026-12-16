# ISLP aplicado a WDO e WIN (B3)

Estudo do curso **Statistical Learning with Python** (Stanford Online / edX, Hastie & Tibshirani), aplicando cada capítulo a dados **negócio a negócio** dos minicontratos futuros da B3:

- **WDO**: mini dólar
- **WIN**: mini Ibovespa

A ideia não é só refazer os labs do livro. Em cada capítulo, levo o método para dados reais de mercado e procuro dinâmicas nesses dois ativos, que são muito líquidos.

- Livro: *An Introduction to Statistical Learning with Applications in Python* (James, Witten, Hastie, Tibshirani, Taylor, 2023). PDF gratuito em [statlearning.com](https://www.statlearning.com/).
- Curso: [edX — Statistical Learning with Python](https://learning.edx.org/course/course-v1:StanfordOnline+SOHS-YSTATSLEARNINGP+1T2024/home)
- Glossário: [GLOSSARIO.md](GLOSSARIO.md), com os conceitos de mercado, microestrutura e estatística usados no estudo.

## Principais resultados

Amostra de 32 pregões, de 20/10 a 04/12/2026. Premissas, limitações e números completos estão em cada relatório.

- **A direção do próximo minuto não é previsível com estes dados.** Nem o fluxo de agressão, nem os retornos passados, nem o outro ativo: nenhum dos 18 testes de antecipação passa nem de \|t\| > 1,96, e os modelos dos capítulos 2 e 3 ficam com R² fora da amostra entre −0,42% e +0,14%, praticamente o de prever a média. Nos classificadores do cap. 4, o sinal do movimento mostra reversões significativas no treino, do retorno no WDO (compatível com o *bid-ask bounce*) e do fluxo no WIN, que não melhoram a classificação no teste de forma clara ([exploração](relatorios/00_exploracao_wdo_win.md), [cap. 2](relatorios/ch02_statistical_learning.md), [cap. 3](relatorios/ch03_linear_regression.md), [cap. 4](relatorios/ch04_classification.md)).
- **A intensidade do próximo minuto é previsível, e o efeito é medido com precisão.** Cada bp de \|retorno\| num minuto acrescenta cerca de 0,3 bp ao seguinte, com estatística t de 15 a 16 com erros-padrão HAC; sorteando pregões inteiros no bootstrap, o erro-padrão fica 2,6 vezes maior e t cai para 5,9, ainda significativo. Com horário e defasagens, a regressão linear tem R² fora da amostra de ~14% no WDO e entre 10% e 13% no WIN ([cap. 3](relatorios/ch03_linear_regression.md), [cap. 2](relatorios/ch02_statistical_learning.md)).
- **O que melhora a previsão é a memória, não o método.** Uma média do \|retorno\| dos últimos 30 minutos (o modelo HAR, referência de mercado para volatilidade) prevê a intensidade melhor que as 9 features dos capítulos 2 a 4: R² fora da amostra de 18% contra 14% no WDO e de 13% contra 10% no WIN ([cap. 4](relatorios/ch04_classification.md)).
- **Com dezenas de features, a intensidade melhora; a direção, não.** Com 45 features candidatas, mínimos quadrados, seleção passo a passo, ridge, lasso, PCR e PLS chegam a R² fora da amostra de 19,0% a 19,3% no WDO e de 15,3% a 16,2% no WIN, acima do HAR, de 2,4 a 7,1 erros-padrão por bootstrap de pregões. O ganho vem das features novas, e não do método: um modelo com só 3 features, o HAR da amplitude do minuto (máxima − mínima), chega ao mesmo resultado e ganha do HAR em 22 dos 23 pregões de um teste dia a dia. A volatilidade dos próximos 5 a 30 minutos é bem mais previsível (R² de até 62% no WDO), e a vantagem se mantém também pela QLIKE, a medida de erro própria para volatilidade. Na direção, escolhidos por validação cruzada, o lasso fica sem features e o ridge deixa todos os pesos perto de zero, enquanto Cp e R² ajustado escolhem de 18 a 27 features que pioram o teste ([cap. 6](relatorios/ch06_model_selection.md)).
- **A regularização vale com poucos dados.** Treinando com só 2 pregões, mínimos quadrados com as 45 features tem R² no teste de −4,2% (WDO); o ridge, 10,1%; o lasso, 13,6%; o HAR, com 3 features escolhidas pelo conhecimento do problema, 15,5% ([cap. 6](relatorios/ch06_model_selection.md)).
- **O horário do dia é curvo; a amplitude, quase linear.** Sozinho, o horário explica de 6% a 8% do \|retorno\| do minuto seguinte, com o WDO se acalmando ao longo do dia e um pico do WIN entre 10h e 12h. O \|retorno\| seguinte cresce quase em linha reta com a amplitude, e um GAM não passa o HAR da amplitude linear no 1 minuto; no WIN, o horário curvo vale cada vez mais com o horizonte (+6,9 pontos de R² na volatilidade de 30 minutos). Os atalhos do livro falham aqui: as bandas de confiança clássicas ficam quase 4 vezes estreitas demais, e o GCV escolhe curvas flexíveis demais. O pico do WIN acompanha o relógio de Nova York: com o fim do horário de verão americano, em 01/11, passou das 10h30 para as 11h30 de Brasília. Mesmo assim, o relógio de Nova York sozinho prevê pior que o de Brasília. Multiplicar o horário pelo nível do dia não supera somá-lo, e o GAM logístico melhora a calibração das probabilidades, não a ordenação ([cap. 7](relatorios/ch07_beyond_linearity.md)).
- **Árvores não passam o HAR da amplitude de forma robusta.** Uma árvore só, podada, fica de 2,4 a 9,8 pontos de R² abaixo dele. Florestas, boosting e BART com folhas grandes empatam com ele ou passam por pouco no WDO (a floresta por 0,78 ponto, 2,1 erros-padrão), mas dia a dia o ganho some, e as árvores usam quase só as médias recentes da amplitude. Os atalhos de validação do livro são otimistas aqui: o erro out-of-bag estima 26,4% de R² para a floresta do WIN, contra 21,5% da validação por blocos e 16,4% no teste. Na classificação, florestas e boosting melhoram o log-loss da logística, sem mudar a AUC. O ganho mais regular vem de juntar os dois mundos: uma floresta ajustada nos resíduos do HAR ganha dele em 9 de 10 pregões no 1 minuto do WDO e em todos os 10 nos horizontes do WIN. A vantagem das árvores cresce com o número de pregões de treino ([cap. 8](relatorios/ch08_tree_based.md)).
- **O SVM empata com a logística, e o ganho em probabilidade é da recalibração.** No minuto agitado, o SVM linear erra 37,06% no teste do WDO, contra 37,67% da logística, com AUC um pouco menor; nenhum kernel ganha do linear. Com as 48 features, os dois esquemas de validação escolhem a penalidade mais forte da grade, em que o SVM vira um classificador pela diferença entre as médias das duas classes, mas só a validação por blocos de pregões mostra o custo de uma penalidade fraca; nos kernels, o 5-fold com minutos sorteados do lab escolhe, por diferenças mínimas, kernels flexíveis, que vão pior no teste. Convertidas em probabilidades pelo escalonamento de Platt, as pontuações do SVM melhoram o log-loss da logística, mas a própria logística, recalibrada do mesmo jeito, ganha quase o mesmo; a floresta do cap. 8 segue com o menor log-loss. No minuto extremo, pesos por classe não mudam a ordenação, só o corte. Nos aprofundamentos: a pequena ordenação de direção do WDO (AUC de 0,5247) vem em boa parte de prever se o preço se move, e o que sobra, a reversão do retorno, no limite da significância, não aparece no retorno médio; uma logística ridge bem escolhida empata com o SVM; e nenhuma recalibração ganha sempre (no minuto agitado do WDO, em que as features indicaram mais agitação do que houve, corrigir o nível pelo pregão anterior é a melhor, e Platt piora quando a inclinação de calibração muda do treino para o teste) ([cap. 9](relatorios/ch09_svm.md)).
- **No minuto seguinte, redes neurais não passam o HAR da amplitude, e a RNN empata com a autorregressão; na volatilidade de 30 minutos do WIN, passam.** Uma rede de camada única com as 48 features empata com o HAR (R² no teste de 19,35% contra 19,36% no WDO e de 16,64% contra 16,39% no WIN), com 2.501 parâmetros contra 4. Com a mesma janela de minutos passados, a RNN ganha da autorregressão por mínimos quadrados quando a janela é longa (com 60 minutos, 15,18% contra 7,78% no WIN), mas empata com a autorregressão com ridge, como no exemplo da bolsa de Nova York do livro. A LSTM, a variação mais elaborada da RNN que o livro ajusta, lembra mais do passado que a RNN, que concentra de 93,2% a 98,7% do peso nos últimos 10 minutos, mas não prevê melhor (−0,19 ponto no WDO e +0,52 no WIN, sem significância); no WIN, as duas ficam abaixo do HAR a 2 erros-padrão ou mais. A validação do lab, com minutos ou janelas sorteadas, estima R² de 24,64% a 30,91%, contra 15,41% a 19,59% no teste. A dupla descida aparece, mas, com pouco sinal, interpolar continua sendo sobreajuste. Na volatilidade dos próximos 30 minutos do WIN, a LSTM passa o HAR com o mesmo horário (R² de 52,28% contra 47,21%, erro menor em 9 de 10 pregões); uma autorregressão linear com as mesmas entradas chega ao R² das redes na validação, mas cai no teste (41,71%): o ganho vem de ponderar os minutos da janela com pesos flexíveis, o que as redes estimam de forma mais estável, e não há evidência de que precise da não linearidade. No WDO, as redes não passam o HAR. Dimensionar a posição pela volatilidade prevista pelo HAR deixa o risco realizado muito mais estável que o tamanho fixo: no WDO, com tamanho fixo, o risco no teste ficou 28,66% acima do planejado e passou do dobro dele em 18,15% dos minutos; com o HAR, 4,85% e 2,38% ([cap. 10](relatorios/ch10_deep_learning.md)).
- **O tempo até o preço andar um stop é, em boa parte, o de um movimento browniano com a volatilidade prevista.** O preço leva cerca de meia hora para andar 10 pontos no WDO ou 500 no WIN (mediana de 33 e 34 minutos no treino). Com a volatilidade prevista pelo HAR acima da mediana, o risco de toque é de 2,29 a 3,16 vezes o do grupo de baixo; a tendência recente parece importar pelo teste log-rank e deixa de importar com o erro-padrão por pregão. Sem nenhum parâmetro ajustado aos tempos, o browniano com essa volatilidade ordena as entradas quase tão bem quanto o modelo de Cox (índice C de 0,7224 contra 0,7156 no WDO e de 0,6838 contra 0,6962 no WIN) e, no WDO, dá a melhor probabilidade de toque em 30 minutos. Medido pela variância acumulada, em vez de minutos, o tempo até o toque fica perto do de um browniano nos dois períodos (no WDO, mediana de 0,82 no treino e no teste, contra 33 e 18 minutos); e um stop proporcional à volatilidade prevista torna o tempo até ele quase constante (no WDO, mediana de 24 a 36 minutos em todos os decis de volatilidade, contra 8 a 87 com o stop fixo) ([cap. 11](relatorios/ch11_survival_analysis.md)).
- **Não há "tipos de dia" na curva de volatilidade; a estrutura clara é o nível do dia.** Nos 22 pregões de treino, a 1ª componente principal da volatilidade de cada meia hora explica 52,6% da variação no WDO e 42,1% no WIN, tem todas as cargas positivas e é a única que passa com folga de um nulo sem estrutura. Nenhum agrupamento passa de um nulo gaussiano sem grupos, e, no WIN, o índice de Rand ajustado entre os grupos e a divisão outubro × novembro vai de −0,006 a 0,601 conforme a variação escolhida. A estrutura que existe, a abertura de Nova York, que anda uma hora no relógio de Brasília quando os EUA saem do horário de verão (no WIN, o contraste vai de 0,352 em outubro a −0,167 em novembro e fica estável no relógio de lá), a PCA e o agrupamento não isolam; medida pela mudança de horário, a abertura de lá acrescenta 35,704% à volatilidade da meia hora do WIN, mas o perfil fixo no relógio de Brasília prevê a forma de cada pregão quase tão bem quanto o de dois relógios. Parte da forma é ruído de medição: medida com os minutos pares e com os ímpares, a meia hora mediana tem 36,547% (WDO) e 39,171% (WIN) de ruído, e o teste de grupos não veria nem a diferença entre outubro e novembro. A manhã ajuda a prever a volatilidade do resto do dia no WDO, e não no WIN: na média das previsões feitas a cada hora, das 10h às 16h, o R² contra as médias das colunas é de 29,85% no WDO com o HAR das janelas (17,89% com o preenchimento de matrizes de posto 1) e de 4,75% no WIN, dentro do erro ([cap. 12](relatorios/ch12_unsupervised_learning.md)).
- **Entre 136 regras de negociação, só a reversão de curto prazo do WDO passa pelo controle de testes múltiplos, e ela não paga o spread.** Com os resultados diários como observações, 18 das 136 regras (17 sinais × 4 horizontes × 2 ativos) têm p < 5%, contra 6,31 em média em placebos sem efeito nenhum. Com a FWER controlada, sobram 2 pelo Holm e 3 pelo máximo de t reamostrado, todas a reversão de curto prazo do WDO (compatível com o *bid-ask bounce*). O p-valor do livro, que trata os minutos como independentes, dá p < 5% em até 7,44 de 34 regras sem efeito e deixa a FWER em 0,969 mesmo depois do Bonferroni. No teste, as 6 descobertas do Benjamini-Hochberg mantêm a direção, mas encolhem (mediana de 0,556 do resultado do treino), e nenhuma é significativa. Com meio tick por unidade negociada, a reversão de 1 minuto paga 265,82 bps por pregão de custo contra 65,74 de resultado bruto, e o teste SPA, com as 272 estratégias, não acha nenhuma que bata não operar depois do custo (p de 0,2663). Nos negócios um a um, a reversão é, na maior parte, o *bounce*: o lado do último negócio de cada minuto prevê a variação seguinte em −0,3755 tick, perto do −s/2 do spread de Roll (−0,4122), e, com ele, o retorno do minuto deixa de ser significativo. Com 22 pregões e 136 regras, só se detectam efeitos com Sharpe diário perto de 1, e o Bayes empírico, só com o treino, previa boa parte do encolhimento (0,676 do treino previstos contra 0,556 entregues) ([cap. 13](relatorios/ch13_multiple_testing.md)).
- **Uma regressão linear bem especificada compete com o KNN.** Ela vence nos dois ativos (no WIN, por pouco: 12,9% contra 12,3%), contra um KNN com o K escolhido olhando o teste ([cap. 3](relatorios/ch03_linear_regression.md)).
- **Classificar minutos agitados funciona, mas parte do ganho é saber o nível do dia.** Sem nada escolhido olhando o teste, a logística erra 10 a 11 pontos a menos que o melhor chute constante, 3,4 e 4,0 erros-padrão com bootstrap por pregão. Num teste por dia (*walk-forward*), o WIN ganha do melhor chute de cada dia em 20 de 23 dias; o WDO ganha por pouco (11 de 23) e, com o intercepto corrigido pela frequência do pregão anterior, em 16 de 23. Logística, LDA e KNN ficam a décimos de ponto um do outro; QDA e naive Bayes ficam atrás com muitos dados, e o naive Bayes ganha com poucos ([cap. 4](relatorios/ch04_classification.md)).
- **Em eventos raros, o limiar e a calibração pesam mais que o método.** Com o limiar padrão de 0,5, o modelo identifica 3% dos minutos extremos do WDO; com 0,10, 43%. A AUC de 0,74 a 0,76 se mantém no teste, mas o nível das probabilidades segue o regime do treino: no WDO, o teste teve 9,4% de minutos extremos, e o modelo previu 6,5% ([cap. 4](relatorios/ch04_classification.md)).
- **Atalhos de amostragem dependem de o modelo estar certo.** Usar todos os minutos extremos e só uma amostra dos normais (caso-controle) deveria preservar os coeficientes; aqui, os das defasagens do \|retorno\| ficam 49% a 64% maiores, porque o log da chance não é linear nelas ([cap. 4](relatorios/ch04_classification.md)).
- **A validação cruzada do livro superestima o desempenho nestes dados.** Sortear minutos estima o R² do KNN de 2,3 a 6,7 pontos acima do teste, esconde polinômios que explodem num dia novo e puxa a escolha para modelos complexos; validar blocos de pregões fica a 1,1 e 2,2 pontos do teste. Com escolhas honestas, os resultados anteriores se mantêm ([cap. 5](relatorios/ch05_resampling.md)).
- **Na volatilidade, a dependência dura o pregão inteiro.** O erro-padrão de estatísticas de volatilidade cresce com o tamanho do bloco do bootstrap até o pregão: sorteando pregões, é 8 vezes o do bootstrap comum no \|retorno\| médio. Para a direção, o bootstrap comum basta. Numa simulação GARCH, o bootstrap comum cobre 58% em vez de 95% ([cap. 5](relatorios/ch05_resampling.md)).
- **O volume é concentrado em poucos negócios e poucas corretoras.** Os 1% maiores negócios carregam 24% do volume do WDO; as 5 maiores corretoras fazem 70% do volume do WDO e 84% do WIN. Os maiores negócios têm as características de ofertas diretas ([exploração](relatorios/00_exploracao_wdo_win.md)).
- **Caudas gordas e poucos eventos dominantes.** A curtose dos retornos de 1 minuto é 11 (WDO) e 19 (WIN), e poucos pregões concentram os minutos mais influentes nas regressões (26/10 tem de 56% a 75% deles; no WDO, 19/11 tem outros 15%); por isso as análises aparecem com e sem 26/10 ([exploração](relatorios/00_exploracao_wdo_win.md), [cap. 3](relatorios/ch03_linear_regression.md)).
- **Com pouco mais de um mês de dados, parte dos resultados ainda muda com a amostra.** De 22 para 27 pregões, a ordem dos classificadores com muitos dados mudou, e o único teste de antecipação abaixo de 0,05 deixou de ser. De 27 para 32, a regressão linear passou a ganhar do KNN também no WIN, o termo quadrático do cap. 3 ficou significativo no WDO (19/11 entrou no treino), e a diferença entre a amostra caso-controle e a completa deixou de parecer azar. Já a reversão de 1 minuto do WDO fica mais forte a cada amostra, como se espera de um efeito real. Por isso a incerteza é medida com bootstrap por pregão e com um teste por dia ([cap. 3](relatorios/ch03_linear_regression.md), [cap. 4](relatorios/ch04_classification.md), [cap. 5](relatorios/ch05_resampling.md), [exploração](relatorios/00_exploracao_wdo_win.md)).

## Progresso

| Cap. | Tema | Aplicação em WDO/WIN | Status |
|---|---|---|---|
| 2 | Statistical Learning | Exploração dos dados: volume intradiário, caudas, autocorrelação, fluxo × retorno | ✅ aulas (19/11/2026); exploração no [notebook 00](notebooks/00_exploracao_wdo_win.ipynb); f(X), viés-variância, dimensionalidade e Bayes no [notebook do cap. 2](notebooks/ch02_statistical_learning.ipynb) |
| 3 | Regressão linear | Intensidade e direção do próximo minuto: testes t e F, intervalos, dummies de horário, interações, diagnósticos e erros robustos | ✅ aulas (22/11/2026); inferência e diagnósticos no [notebook do cap. 3](notebooks/ch03_linear_regression.ipynb) |
| 4 | Classificação | Agitação, eventos extremos e direção do próximo minuto; número de negócios: logística (simples, múltipla, multinomial), caso-controle, LDA/QDA, naive Bayes, KNN, limiar e ROC, Poisson; referência EWMA/HAR, recalibração, comparação pareada, bootstrap por pregão e walk-forward | ✅ aulas (28/11/2026); todos os métodos do capítulo no [notebook do cap. 4](notebooks/ch04_classification.ipynb) |
| 5 | Reamostragem | Conjunto de validação, LOOCV, k-fold com minutos sorteados × blocos de pregões × embargo × *walk-forward*; seleção dentro do fold; bootstrap comum, por blocos, estacionário e por pregões; simulação GARCH; carteira de variância mínima WDO/WIN | ✅ aulas (29/11/2026); todos os temas do capítulo no [notebook do cap. 5](notebooks/ch05_resampling.ipynb) |
| 6 | Seleção e regularização | Melhor subconjunto, seleção passo a passo, Cp/AIC/BIC, ridge, lasso, PCR e PLS com 45 features candidatas (defasagens, médias móveis, amplitude, fluxo, horário, outro ativo); poucos dados e alta dimensão | ✅ aulas (05/12/2026); todos os temas do capítulo no [notebook do cap. 6](notebooks/ch06_model_selection.ipynb) |
| 7 | Além da linearidade | Polinômios, funções degrau, splines (cúbica, natural, suavizada; base truncada × B-spline), regressão local e GAMs (backfitting, coeficiente variável): o horário do dia, a amplitude e o fluxo na direção; bandas de confiança com bootstrap por pregões; relógio de Nova York, sazonalidade multiplicativa e calibração do GAM logístico | ✅ aulas (06/12/2026); todos os temas do capítulo no [notebook do cap. 7](notebooks/ch07_beyond_linearity.ipynb) |
| 8 | Métodos baseados em árvores | Árvores de regressão e de classificação com poda, árvores × modelos lineares, bagging e random forest (erro out-of-bag, importância das variáveis), boosting (parada antecipada, dependência parcial) e BART: intensidade, horizontes, classificação e direção; QLIKE e perda gama, curva de aprendizado e HAR com árvores nos resíduos | ✅ aulas (09/12/2026); todos os temas do capítulo no [notebook do cap. 8](notebooks/ch08_tree_based.ipynb) |
| 9 | Máquinas de vetores de suporte | Hiperplano e margem, classificador de vetores de suporte (o C do livro e o do scikit-learn), kernels polinomial e radial, curvas ROC, um contra um e um contra todos, perda hinge × logística, regressão por vetores de suporte; além do livro: pesos por classe no minuto extremo, direção, probabilidades pelo escalonamento de Platt, degeneração do SVM, SVM × logística ridge, recalibração isotônica e pelo pregão anterior, kernel radial aproximado (Nyström) | ✅ aulas (12/12/2026); todos os temas do capítulo no [notebook do cap. 9](notebooks/ch09_svm.ipynb) |
| 10 | Aprendizado profundo | Redes de camada única e de várias camadas, ajuste (minilotes, ridge, dropout, parada antecipada), autorregressão × RNN × LSTM em janelas de minutos, a memória de cada modelo, a dupla descida e, no aprofundamento, a volatilidade de 15 e 30 minutos e o dimensionamento da posição (PyTorch, CPU) | ✅ aulas (13/12/2026); todos os temas aplicáveis do capítulo no [notebook do cap. 10](notebooks/ch10_deep_learning.ipynb) |
| 11 | Sobrevivência | Tempo até o preço andar ±N ticks, com censura no fim do pregão: descartar × Kaplan-Meier e censura informativa com a verdade conhecida, Kaplan-Meier com Greenwood × bootstrap por pregões, log-rank × Cox com erro-padrão por pregão, Cox (riscos proporcionais, a escala das amplitudes), Cox com lasso (minutos sorteados × blocos de pregões), índice C e, no aprofundamento, o movimento browniano como modelo de sobrevivência, a probabilidade de toque em 30 minutos, o relógio de volatilidade e o stop proporcional à volatilidade | ✅ aulas (14/12/2026); todos os temas aplicáveis do capítulo no [notebook do cap. 11](notebooks/ch11_survival_analysis.ipynb) |
| 12 | Não supervisionado | PCA das 48 features dos minutos (bootstrap por minutos × pregões, escala) e da curva de volatilidade dos pregões (análise paralela), preenchimento de matrizes (as janelas sem preço de 26/10 e a tarde prevista às 12h; entradas sorteadas × tardes inteiras), k-means (ótimos locais, nível × forma), agrupamento hierárquico (distância × ligação, dendrogramas, mapa de calor), validação dos grupos (nulo gaussiano, bootstrap, ARI com o período, decisões pequenas) e, no aprofundamento, grupos de minutos, a abertura de Nova York, o ruído de medição da forma do dia (confiabilidade por metades e poder do teste de grupos), os dois relógios na curva inteira (o horário de verão como experimento natural, placebo no feriado dos EUA) e a previsão do resto do dia a cada hora | ✅ aulas (14/12/2026); todos os temas aplicáveis do capítulo no [notebook do cap. 12](notebooks/ch12_unsupervised_learning.ipynb) |
| 13 | Testes múltiplos | Um zoológico de 136 regras de negociação (17 sinais × 4 horizontes × 2 ativos): um teste e o poder, o desafio dos testes múltiplos com placebos (os sinais de um pregão nos retornos de outro), p-valores por minutos × por pregões, FWER (Bonferroni, Holm), Tukey e Scheffé nas horas do pregão (grupos independentes × pareado, T² de Hotelling), FDR (Benjamini-Hochberg) com a verdade conhecida, p-valores e FDR por reamostragem (embaralhando minutos × permutando pregões, máximo de t em degraus, algoritmo 13.4) e, no aprofundamento, o período de teste, o custo de meio tick, o efeito mínimo detectável, o *reality check* de White e o SPA de Hansen depois do custo, o *bid-ask bounce* nos negócios (spread de Roll e lado do último negócio) e o encolhimento previsto (Bayes empírico, fórmula de Tweedie e Sharpe deflacionado) | ✅ aulas (15/12/2026); todos os temas do capítulo no [notebook do cap. 13](notebooks/ch13_multiple_testing.ipynb) |

## Amostra atual

32 pregões, de 20/10/2026 a 04/12/2026, com o vencimento principal de WDO e WIN em barras de 1 minuto. Detalhes no [notebook 00](notebooks/00_exploracao_wdo_win.ipynb).

![Preços de WDO e WIN, 20/10 a 04/12/2026](figures/precos_wdo_win.png)

O salto em 26/10 é real: de sexta para segunda, o WDO abriu **+9,2%** e o WIN **−14,9%**. É um dia atípico, que altera vários resultados, e por isso as análises são feitas com e sem ele. Depois, até 23/11, o dólar subiu e o índice caiu devagar; na semana de 23/11, o movimento se inverteu (em 26/11, o WIN subiu 6,7% e o WDO caiu 3,0% no dia). De 30/11 a 04/12, o índice devolveu parte da alta (de 179,8 mil para 171,0 mil pontos no fechamento) e o dólar voltou a subir (de 5.607,5 para 5.730). Em 30/11, o WDO passou para o vencimento de janeiro, que negociava ~0,6% acima do de dezembro, e o gráfico tem um pequeno degrau artificial nessa data.

## Relatórios

Cada estudo tem uma nota com as perguntas respondidas, as premissas, os achados e um apêndice técnico. O notebook correspondente traz o código e o detalhamento.

| Estudo | Relatório | Notebook |
|---|---|---|
| Exploração dos dados de WDO e WIN | [relatorios/00_exploracao_wdo_win.md](relatorios/00_exploracao_wdo_win.md) | [notebook 00](notebooks/00_exploracao_wdo_win.ipynb) |
| Cap. 2: Statistical Learning | [relatorios/ch02_statistical_learning.md](relatorios/ch02_statistical_learning.md) | [notebook do cap. 2](notebooks/ch02_statistical_learning.ipynb) |
| Cap. 3: Regressão linear | [relatorios/ch03_linear_regression.md](relatorios/ch03_linear_regression.md) | [notebook do cap. 3](notebooks/ch03_linear_regression.ipynb) |
| Cap. 4: Classificação | [relatorios/ch04_classification.md](relatorios/ch04_classification.md) | [notebook do cap. 4](notebooks/ch04_classification.ipynb) |
| Cap. 5: Reamostragem | [relatorios/ch05_resampling.md](relatorios/ch05_resampling.md) | [notebook do cap. 5](notebooks/ch05_resampling.ipynb) |
| Cap. 6: Seleção e regularização | [relatorios/ch06_model_selection.md](relatorios/ch06_model_selection.md) | [notebook do cap. 6](notebooks/ch06_model_selection.ipynb) |
| Cap. 7: Além da linearidade | [relatorios/ch07_beyond_linearity.md](relatorios/ch07_beyond_linearity.md) | [notebook do cap. 7](notebooks/ch07_beyond_linearity.ipynb) |
| Cap. 8: Métodos baseados em árvores | [relatorios/ch08_tree_based.md](relatorios/ch08_tree_based.md) | [notebook do cap. 8](notebooks/ch08_tree_based.ipynb) |
| Cap. 9: Máquinas de vetores de suporte | [relatorios/ch09_svm.md](relatorios/ch09_svm.md) | [notebook do cap. 9](notebooks/ch09_svm.ipynb) |
| Cap. 10: Aprendizado profundo | [relatorios/ch10_deep_learning.md](relatorios/ch10_deep_learning.md) | [notebook do cap. 10](notebooks/ch10_deep_learning.ipynb) |
| Cap. 11: Análise de sobrevivência | [relatorios/ch11_survival_analysis.md](relatorios/ch11_survival_analysis.md) | [notebook do cap. 11](notebooks/ch11_survival_analysis.ipynb) |
| Cap. 12: Aprendizado não supervisionado | [relatorios/ch12_unsupervised_learning.md](relatorios/ch12_unsupervised_learning.md) | [notebook do cap. 12](notebooks/ch12_unsupervised_learning.ipynb) |
| Cap. 13: Testes múltiplos | [relatorios/ch13_multiple_testing.md](relatorios/ch13_multiple_testing.md) | [notebook do cap. 13](notebooks/ch13_multiple_testing.ipynb) |

## Dados

**Fonte:** B3, [Boletim Diário do Mercado](https://www.b3.com.br/pt_br/market-data-e-indices/servicos-de-dados/market-data/consultas/boletim-diario/boletim-diario-do-mercado/) → *Derivativos → Derivativos de bolsa → Negócio a negócio*.

**Endereço de download:** a página do Boletim é só uma moldura. O conteúdo vem do aplicativo `arquivos.b3.com.br/bdi`, e o botão "Negócio a negócio → Derivativos" desse aplicativo baixa de `https://drp.b3.com.br/rapinegocios/tickercsv/AAAA-MM-DD?type=1` (`type=1` = derivativos, `type=2` = renda variável). Isso está no código público do aplicativo: `config.js` define `tickerApi` e a função `GetStorageUrl2` monta a URL, conferido em 20/11/2026. O script usa a mesma URL, então os arquivos são os mesmos do download manual.

**Como obter:** `python -m src.b3_download --dias 30` baixa os pregões que ainda não estão em `data/raw/`. Ele faz uma requisição por pregão, com pausa entre elas, e grava os `.zip` sem descompactar. Também dá para baixar manualmente pelo site e salvar na mesma pasta. A B3 só mantém os pregões mais recentes: em 18/11/2026, o dia 19/10 já não estava disponível. Por isso vale rodar o download com frequência para acumular histórico. Os dados **não são versionados** (`data/` está no `.gitignore`), por tamanho e pelos termos de uso da B3.

**Layout** (Glossário B3 *Negócios Listados*, separador `;`, decimal `,`):

| Coluna | Significado |
|---|---|
| `DataReferencia` / `DataNegocio` | data (AAAA-MM-DD) |
| `CodigoInstrumento` | ticker (ex.: `WDOZ26`, `WINZ26`) |
| `AcaoAtualizacao` | 0 = negócio, 2 = cancelado (removido no carregamento) |
| `PrecoNegocio`, `QuantidadeNegociada` | preço e quantidade |
| `HoraFechamento` | HHMMSSmmm, horário de Brasília |
| `CodigoIdentificadorNegocio` | id do negócio |
| `TipoSessaoPregao` | 1 = regular, 6 = after hours |
| `CodigoParticipanteComprador` / `Vendedor` | código numérico da corretora de cada lado (os nomes vêm da [busca de participantes da B3](https://www.b3.com.br/pt_br/produtos-e-servicos/participantes/busca-de-participantes/participantes/); ver `src/corretoras.py`) |
| `TipoDoCanal` | existe no arquivo real, mas não aparece no glossário |

**O que o arquivo real mostra** (pregão de 17/11/2026, `17-11-2026_NEGOCIOSAVISTA_DRV.txt`):
- Tamanho: 50 MB zipado, 520 MB de texto, 7,2 milhões de negócios. Só o WIN tem 5,9 milhões e o WDO 0,8 milhão. O loader lê em blocos e guarda apenas WDO/WIN, ocupando cerca de 300 MB por pregão em memória.
- **Cancelamento:** o negócio original (`AcaoAtualizacao = 0`) continua no arquivo, e o cancelamento entra como uma linha nova (`= 2`) com o mesmo instrumento e id. O loader remove as duas.
- **Ids:** `CodigoIdentificadorNegocio` só é único *dentro* de cada instrumento. WDO e WIN repetem ids.
- **Datas:** algumas centenas de linhas têm `DataNegocio` diferente do pregão (por exemplo, 01h do dia anterior) e são descartadas.
- **Mesmo milissegundo:** cerca de 3/4 dos negócios dividem o milissegundo com outro (75% no WIN e 78% no WDO). A ordem do arquivo é preservada com uma ordenação estável.

- **Negócios diretos:** o arquivo também não marca os negócios diretos (a corretora casa dois clientes dela, sem agressor). As barras trazem duas versões do fluxo: `imbalance`, com todos os negócios, e `imbalance_sem_diretos`, sem os prováveis diretos (proxy baseada nas regras da B3; ver `direct_trade_proxy` em `src/features.py` e o [glossário](GLOSSARIO.md#negócio-direto-oferta-direta-cross-trade)).

> ⚠️ O arquivo **não informa o lado agressor**. O fluxo de compra e venda é *estimado* pela *tick rule* (Lee & Ready, 1991): se o preço sobe em relação ao negócio anterior, conta como compra agressora. Isso é uma aproximação e vale lembrar disso ao interpretar os resultados.

## Estrutura

```
src/
  b3_download.py # baixa os .zip de negócio a negócio para data/raw/
  b3_loader.py   # lê um .zip, filtra WDO/WIN, remove cancelados, monta timestamps
  features.py    # vencimento principal, tick rule, leilões, proxy de negócios diretos, barras, defasagens, retornos futuros, spread de Roll
  corretoras.py  # código da corretora -> nome curto (lista oficial de participantes da B3)
  dataset.py     # features, alvos e divisão treino/teste dos capítulos 2 a 8 (e as 45 candidatas do cap. 6)
  validacao.py   # validação cruzada: minutos sorteados, blocos de pregões, walk-forward, regra de 1 erro-padrão
  selecao.py     # melhor subconjunto, seleção passo a passo, Cp/AIC/BIC, ridge, PCR e PLS (cap. 6)
  arvores.py     # poda por complexidade de custo de uma árvore já crescida, para todos os α de uma vez (cap. 8)
  redes.py       # janelas de minutos, redes densas e recorrentes (RNN, LSTM) e o laço de treino em PyTorch (cap. 10)
  sobrevivencia.py # tempo até o toque, variância realizada, curva e simulação do browniano e log-rank × escore de Cox (cap. 11)
  nao_supervisionado.py # matriz pregões × meias horas (também só com os minutos pares ou ímpares), preenchimento de matrizes (algoritmo 12.1) e ARI contra permutações (cap. 12)
  testes_multiplos.py # grade pregões × minutos, t de muitas regras para qualquer pareamento de pregões, Bonferroni, Holm e Benjamini-Hochberg vetorizados, máximo de t em degraus, FDR por reamostragem, reality check e SPA, Bayes empírico (mistura de dois grupos e Tweedie) e Sharpe deflacionado (cap. 13)
  pipeline.py    # processa um pregão por vez: data/raw/*.zip -> data/processed/*.parquet
  manifesto.py   # lista dos pregões usados, com o SHA-256 de cada arquivo da B3
  executar.py    # refaz tudo: testes, pipeline, comparação com o manifesto e notebooks
tests/           # testes do código de src/ com dados sintéticos (pytest)
relatorios/      # uma nota de pesquisa por estudo (.md)
  dados_usados.csv  # manifesto: os pregões e hashes que geraram os números das notas
notebooks/
  00_exploracao_wdo_win.ipynb
  ch02_statistical_learning.ipynb
  ch03_linear_regression.ipynb
  ch04_classification.ipynb
  ch05_resampling.ipynb
  ch06_model_selection.ipynb
  ch07_beyond_linearity.ipynb
  ch08_tree_based.ipynb
  ch09_svm.ipynb
  ch10_deep_learning.ipynb
  ch11_survival_analysis.ipynb
  ch12_unsupervised_learning.ipynb
  ch13_multiple_testing.ipynb
  chXX_*.ipynb   # um por capítulo do curso
data/            # (não versionado) raw/ = .zip da B3, processed/ = parquet
```

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # só para o cap. 10
```

Depois:

```bash
python -m src.b3_download --dias 30   # ~55 MB por pregão
python -m src.pipeline                # ~1 min por pregão; só processa os dias novos
python -m src.pipeline --refazer      # reprocessa tudo (quando o cálculo das barras mudar)
```

e abra `notebooks/00_exploracao_wdo_win.ipynb`. Os notebooks leem os Parquet de `data/processed/`. Um pregão de WDO+WIN tem cerca de 6,7 milhões de negócios, e processar um dia por vez mantém a memória sob controle.

**Testes e reprodução completa:**

```bash
python -m pytest                              # testes de src/ (~20 s; não precisam dos dados da B3)
python -m src.executar                        # testes + pipeline + comparação com o manifesto + os 13 notebooks (~113 min)
python -m src.executar --atualizar-manifesto  # depois de revisar os textos, registra a amostra nova
```

`relatorios/dados_usados.csv` lista os pregões que geraram os números das notas, com o SHA-256 de cada arquivo da B3: quem tiver os mesmos arquivos obtém os mesmos resultados. O `executar` avisa quando os arquivos de `data/raw/` diferem do manifesto, porque nesse caso os notebooks são refeitos com dados novos, mas os textos ainda citam a amostra anterior.

## Cuidados metodológicos

- **Sem k-fold com minutos sorteados.** O teste final é sempre um período posterior ao treino. Dentro do treino, a validação cruzada separa blocos de pregões ou usa *walk-forward*; o [cap. 5](relatorios/ch05_resampling.md) mede quanto o k-fold comum superestima o desempenho.
- **Toda escolha entra na validação.** Seleção de features, K, grau ou especificação são refeitos dentro de cada fold, nunca com todos os dados antes de validar.
- **Incerteza com dependência.** Erros-padrão de estatísticas de volatilidade vêm de bootstrap por pregões; HAC e bootstrap comum subestimam a incerteza quando o regime dura o dia inteiro.
- **Retornos não atravessam a noite.** Alvos e defasagens são calculados dentro de cada pregão.
- **Viés de mineração de dados (cap. 13).** Testar muitos sinais e reportar só o melhor gera falsos positivos. Todos os testes ficam registrados, e, quando muitos sinais são testados juntos, os p-valores vêm dos resultados por pregão e passam por uma correção (Holm, máximo de t reamostrado ou Benjamini-Hochberg) conferida em placebos. No [cap. 13](relatorios/ch13_multiple_testing.md), 18 de 136 regras passam a 5%, e 2 sobrevivem ao Holm.
- **Custos.** Um sinal estatisticamente significativo pode não sobreviver ao *spread* e aos emolumentos. Na hora de avaliar, a comparação é sempre contra 1 tick de custo. No [cap. 13](relatorios/ch13_multiple_testing.md), meio tick por unidade negociada (1 tick por ida e volta) deixa negativas todas as descobertas do WDO, e nenhuma das 272 estratégias bate não operar depois do custo pelo teste SPA.

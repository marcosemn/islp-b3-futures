# Cap. 4: Classificação aplicada a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Treino de 20/10 a 19/11 (22 pregões) e teste de 23/11 a 04/12 (10 pregões); a validação *walk-forward* testa cada dia de 03/11 a 04/12. **Versão:** 05/12/2026. **Detalhamento e código:** [notebook do cap. 4](../notebooks/ch04_classification.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#classificação-islp-cap-4).

---

## Perguntas respondidas

**1. Os classificadores do capítulo separam os minutos agitados dos calmos melhor que um chute?**
Sim. Sem nenhuma escolha feita olhando o teste, a logística erra 38,6% (WDO) e 37,2% (WIN), contra 49,6% e 47,7% do melhor chute constante. Sorteando pregões inteiros, o ganho fica 3,4 e 4,0 erros-padrão acima de zero. Num teste por dia, o WIN ganha do melhor chute de cada dia em 20 de 23 dias; o WDO ganha por pouco (0,6 ponto, em 11 dias) e chega a 1,9 ponto com o intercepto corrigido pela frequência recente ([A2](#a2-logística-múltipla-e-confusão), [A10](#a10-recalibração) e [A11](#a11-incerteza-das-comparações)).

**2. Para um evento raro (o 5% de minutos mais agitados), o limiar padrão de 0,5 serve?**
Não. Com 0,5, o modelo identifica 3% (WDO) e 4% (WIN) dos minutos extremos, e no WDO erra mais que dizer "nunca é extremo". Baixando o limiar para 0,10, identifica 43% no WDO, ao custo de marcar 18% dos minutos. A escolha depende do custo de cada erro ([A5](#a5-tipos-de-erro-limiar-e-roc)).

**3. Algum método de classificação é claramente melhor que os outros nestes dados?**
Não entre os melhores: logística, LDA e KNN ficam a menos de 0,5 ponto um do outro no alvo `agitado`. Com muitos dados, QDA e naive Bayes normal ficam de 2 a 5,5 pontos atrás, uma diferença maior que o acaso; com poucos, o naive Bayes ganha. O que mais melhora a previsão não é o método, e sim a feature: uma média do \|retorno\| dos últimos 30 minutos já faz o trabalho das 9 features ([A7](#a7-comparação-dos-métodos), [A9](#a9-a-referência-de-volatilidade-ewma-e-har) e [A11](#a11-incerteza-das-comparações)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 e 3.** As 9 features e a divisão por data vêm de `src/dataset.py`. Os alvos são do minuto seguinte: `agitado` (\|retorno\| acima da mediana do treino), `extremo` (acima do percentil 95 do treino; 5% do treino), `direcao` (sobe, parado, cai) e `negocios_fwd` (número de negócios).
2. **Os limiares dos alvos vêm do treino.** Por isso, no teste, 50% (WDO) e 52% (WIN) dos minutos são "agitados", e no WDO 9,4% são "extremos", quase o dobro do treino.
3. **O teste só mede desempenho.** Os únicos parâmetros escolhidos, o K do KNN e a meia-vida da EWMA, são escolhidos numa validação dentro do treino (os primeiros 70% dos pregões do treino ajustam, o restante valida).
4. **A referência é o melhor chute constante** no teste (prever sempre a mesma classe), a mais exigente possível para um chute. No walk-forward, entram duas: o melhor chute de cada dia, que é inalcançável, e a classe mais frequente no pregão anterior, que daria para usar em tempo real.
5. **Erros-padrão HAC nos testes de coeficientes.** As exceções estão indicadas: o teste de razão de verossimilhança e a comparação dos coeficientes caso-controle usam os erros-padrão usuais.
6. **A logística é estimada sem penalização**, por máxima verossimilhança, como no livro.
7. **A amostragem caso-controle é testada só no WIN.** É uma demonstração do método, não uma escolha de modelo.
8. **Minutos não são independentes.** As tabelas de desempenho das seções 1 a 10 mostram só as taxas de erro; a incerteza das comparações vem de bootstrap por blocos de pregão e de um teste por dia (A11). *Testado:* com 22 pregões, o ranking de alguns métodos era outro (A7).

---

## Achados

### A1. Regressão linear × logística
- **A regressão linear prevê probabilidades impossíveis:** 13% (WDO) e 14% (WIN) das previsões para `extremo` ficam abaixo de zero. Com três classes, a codificação decide a resposta: trocar a ordem dos números muda a previsão de todos os minutos.
- **A chance de o próximo minuto ser agitado cresce com o \|retorno\| atual:** cada bp a multiplica por 1,17 (WDO) e 1,11 (WIN). No WDO, a probabilidade vai de 41% (minuto parado) a 60% (5 bps) e 77% (10 bps).
- *Limitação:* a curva em S exagera no 1% de minutos mais agitados do WIN (93% previstos contra 81% observados no treino).

![Logística × regressão linear e a log-verossimilhança](../figures/ch04_logistica.png)

### A2. Logística múltipla e confusão
- **Importam as mesmas features do cap. 3:** \|retorno\| atual e defasado, volume e horário (p-valor ≈ 0). Das 8 features de direção nos dois ativos, 6 têm p-valor entre 0,11 e 0,58; as outras duas, no WIN, têm efeito pequeno, e só `imbalance` passa na correção de Bonferroni.
- **No teste, 10 a 11 pontos abaixo do chute:** 38,6% contra 49,6% (WDO) e 37,2% contra 47,7% (WIN).
- **Confusão:** sozinho, o coeficiente do volume é 0,54 (WDO) e 0,73 (WIN); com as outras features, 0,23 e 0,28, porque o volume anda junto com o \|retorno\| e com o horário. Ao contrário do cap. 3, em que o alvo era o \|retorno\| em bps, aqui o volume continua significativo.

### A3. Direção do próximo minuto
- **O teste conjunto da multinomial é significativo (p-valor ≈ 0), mas por intensidade:** os coeficientes de "cai" e de "sobe" contra "parado" são quase iguais. O que eles separam é "o preço se moveu" de "ficou parado".
- **Só sobe × cai, há reversões no treino nos dois ativos, e as duas passam na correção de Bonferroni.** No WDO, do retorno (coeficiente de `ret` de −0,025 por bp, p-valor 0,0001), compatível com o *bid-ask bounce* (Roll, 1984). No WIN, do fluxo (coeficiente de `imbalance` de −0,58, p-valor 0,0001); com 22 pregões, esse p-valor era 0,008 e não passava.
- **No teste, nenhuma das duas ajuda de forma clara:** 54,1% de erro contra 55,0% do chute no WDO (~1,5 erro-padrão) e 51,7% contra 51,5% no WIN. Com 22 pregões, a vantagem do WIN era de 1,8 ponto; com 27, caiu para 0,4; com 32, virou desvantagem de 0,2.
- **Referência e softmax dão as mesmas probabilidades** (diferença máxima de 0,0008), confirmando que só os coeficientes dependem da classe de referência.

### A4. Análise discriminante (LDA)
- **As hipóteses do LDA falham, e mesmo assim ele quase coincide com a logística.** O \|retorno\| é muito assimétrico (assimetria de 2,8 a 4,1) e varia 1,5 a 1,6 vez mais antes de minutos agitados. Ainda assim, a fronteira com uma feature fica em 2,51 bps (WDO) e 3,73 bps (WIN), contra 2,43 e 3,59 da logística, e com 9 features a correlação do log da chance entre os dois no teste é 0,996 nos dois ativos.
- **Com classes do mesmo tamanho, a fronteira do LDA é a média da feature.** Num alvo artificial, separado pela mediana, isso põe a fronteira longe do lugar certo (3,73 contra 2,41 bps), e o LDA erra 15% no treino, enquanto a logística separa as classes e tem o coeficiente explodindo (3.476, com erro-padrão de 2.497).
- **Matriz de confusão (`agitado`, limiar 0,5):** sensibilidade de 65,6% (WDO) e 60,8% (WIN), especificidade de 57,4% e 64,6%. No WDO, o LDA marca agitação em 54% dos minutos, quando 50% foram agitados.
- **Gráfico de Fisher:** as três classes de direção se sobrepõem por inteiro.

![Distribuição do \|retorno\| em cada classe e as fronteiras](../figures/ch04_lda_1d.png)

![Direções discriminantes de Fisher](../figures/ch04_fisher.png)

### A5. Tipos de erro, limiar e ROC
- **O limiar de 0,5 é inútil para o evento raro:** identifica 3,4% (WDO) e 3,8% (WIN) dos minutos extremos. No WDO, erra 9,6%, mais que dizer "nunca é extremo" (9,4%).
- **Baixar o limiar troca um erro pelo outro:** no WDO, com 0,10, o modelo pega 43% dos extremos e marca 18% dos minutos; com 0,05, pega 70% e marca 38%. A precisão com 0,10 é de 22%, mais que o dobro da frequência de extremos.
- **A ordenação funciona; o nível, não necessariamente.** A AUC é 0,74 (WDO) e 0,76 (WIN) para `extremo` (0,655 e 0,663 para `agitado`). Mas no WDO o teste teve 9,4% de minutos extremos, quase o dobro do treino, e o modelo previu em média 6,5%.

![Erros conforme o limiar e curvas ROC](../figures/ch04_limiar_roc.png)

### A6. Amostragem caso-controle
- **Com o intercepto corrigido, o modelo com 1 controle por caso chega perto do nível:** 5,7% de extremos previstos no treino, contra 5,0% reais (38% sem a correção).
- **As features perdem precisão:** o erro-padrão médio é 1,93 vez o de todos os minutos com 1 controle por caso, 1,26 vez com 5 e 1,11 vez com 10.
- **E, aqui, também mudam, porque o modelo não está certo.** Num sorteio, 4 das 9 diferenças em relação ao modelo completo passam de 2 erros-padrão, e duas passam do limite de Bonferroni para 9 comparações. Não é azar: em 50 sorteios, os coeficientes de `abs_ret_l1` e `abs_ret_l2` ficam acima dos de todos os minutos em 50 e 48, em média 64% e 49% maiores. Os quadrados dessas duas defasagens são significativos (p-valor ≤ 0,0001, HAC): o log da chance não é linear nelas, e a garantia do caso-controle, que supõe o modelo logístico certo, deixa de valer. Com 27 pregões, só uma diferença passava de 2 erros-padrão, e parecia azar do sorteio.

### A7. Comparação dos métodos
- **Com poucos dados, o naive Bayes ganha.** Com 30 minutos de treino, ele erra 43,9% (WDO) e 42,6% (WIN), à frente de todos os outros. As features não são independentes dentro das classes (correlações de 0,21 a 0,48), e mesmo assim, com poucos dados, o viés dessa hipótese custa menos que a variância que ela economiza.
- **Com milhares de minutos, logística e LDA passam à frente:** com o treino inteiro, o LDA erra 38,5% (WDO) e 37,4% (WIN), e o naive Bayes normal fica 2,0 e 4,4 pontos atrás. A QDA não compensa em nenhum tamanho. Com 22 pregões, os métodos ficavam a menos de 1 ponto um do outro com muitos dados: essa ordem depende do período de teste.
- **No teste completo:** no `agitado`, AUC de 0,641 a 0,663; no `extremo`, de 0,721 (LDA no WDO) a 0,775 (QDA no WIN).
- **Sem sinal, modelos mais livres inventam padrões:** na direção, QDA e naive Bayes erram 59% a 65% no WDO, contra 55,0% do chute, porque preveem "parado" em 18% a 36% dos minutos quando só 11% ficaram parados.

![Erro no teste conforme o tamanho do treino](../figures/ch04_tamanho_amostra.png)

### A8. Regressão de Poisson
- **Sobredispersão extrema:** a variância do número de negócios por minuto é 1.005 (WDO) e 5.661 (WIN) vezes a média; a Poisson supõe 1. Os erros-padrão da Poisson ficam de 20 a 67 vezes menores que os HAC. Com HAC, o efeito do \|retorno\| atual no número de negócios seguinte do WIN é pequeno (0,3% por bp, p-valor 0,011); com 27 pregões, não era significativo (p-valor 0,15).
- **Leitura multiplicativa:** 10% mais negócios no minuto atual indicam cerca de 5% mais no seguinte; a última faixa do dia tem 0,53 (WDO) e 0,47 (WIN) vez a atividade da primeira meia hora.
- **Regressão linear e Poisson empatam fora da amostra:** R² de 52,1% e 52,3% no WDO e de 56,9% e 56,4% no WIN. Nenhum modelo prevê valores negativos: com contagens de centenas a milhares por minuto, esse problema do livro não aparece.

![Média × variância do número de negócios e resíduos da regressão linear](../figures/ch04_poisson.png)

### A9. A referência de volatilidade: EWMA e HAR
- **Uma média do \|retorno\| passado já faz o trabalho das 9 features.** Na intensidade do próximo minuto, a regressão só com as 3 médias do HAR (\|retorno\| atual, média de 5 e de 30 minutos) tem R² fora da amostra de 17,8% (WDO) e 12,9% (WIN), contra 14,2% e 9,7% das 9 features. Em `extremo`, a EWMA sozinha tem AUC de 0,764 e 0,777, contra 0,742 e 0,758.
- **O que falta às 9 features é memória.** Com as duas médias no modelo, a de 30 minutos domina: 0,48 (WDO) e 0,52 (WIN) no log da chance por desvio-padrão, contra 0,08 e −0,03 do \|retorno\| atual. O teste de razão de verossimilhança das duas médias dá 249 e 286, com 2 graus de liberdade. A meia-vida escolhida para a EWMA, de 20 (WDO) e 10 minutos (WIN), aponta o mesmo.
- **Somar as 9 features ao HAR acrescenta pouco:** a AUC de `agitado` vai de 0,667 a 0,672 (WDO) e de 0,673 a 0,677 (WIN).

### A10. Recalibração
- **No período de teste, o regime mudou nos extremos do WDO, e as features acompanharam parte da mudança.** Os minutos extremos foram 9,4%, quase o dobro do treino, e a logística, sem correção, subiu a média prevista de 5,0% para 6,5%: os \|retornos\| do teste eram maiores, e o modelo respondeu a eles. É mudança de covariáveis, não só de frequência. Em `agitado`, a frequência ficou perto dos 50% do treino (50,4% no WDO e 52,3% no WIN).
- **Por isso, na divisão fixa, corrigir o intercepto pela frequência dos 5 pregões anteriores às vezes atrapalha.** O log-loss de `agitado` piora nos dois ativos, e o de `extremo` no WIN; só o `extremo` do WDO melhora um pouco (0,2918 para 0,2902), passando do ponto no nível (11,7% previstos para 9,4% realizados). O erro que sobra é de forma: a inclinação de calibração de `extremo` no WDO é 0,71 (probabilidades extremas demais), e nenhuma correção de intercepto resolve isso.
- **Dia a dia, a correção ajuda pouco em `extremo`.** No walk-forward, ela reduz o erro do nível diário de minutos extremos de 2,3 para 2,1 pontos (WDO) e de 1,8 para 1,4 (WIN), mas melhora o log-loss em só 13 e 12 dos 23 dias. Ela chega atrasada nas mudanças bruscas, como a alta de extremos de 19/11 no WDO.

### A11. Incerteza das comparações
- **Contra o chute constante, o erro-padrão honesto é ~3 vezes o da fórmula que supõe minutos independentes.** Os erros da logística têm autocorrelação de só 0,08 (WDO) e 0,06 (WIN) de um minuto para o outro, mas a vantagem sobre o chute muda de um pregão para outro. Sorteando pregões inteiros (bootstrap por blocos), o erro-padrão do ganho é 3,2 (WDO) e 2,7 pontos (WIN), contra 0,9 pela fórmula que supõe minutos independentes.
- **Entre modelos parecidos, a comparação pareada é muito mais precisa.** Logística e LDA erram quase nos mesmos minutos: o erro-padrão da diferença cai de 0,92 ponto (sem parear) para 0,12 e 0,16 (pareado, com bootstrap por dia), e os dois empatam. QDA e naive Bayes normal erram de 2,0 a 5,5 pontos a mais que a logística (de ~3 a ~10 erros-padrão), em 7 a 10 dos 10 dias. As médias do HAR reduzem o erro da logística em 1,17 ponto no WDO e 0,81 no WIN (2,5 e 2,1 erros-padrão).
- **Num teste por dia, o WIN mostra sinal consistente, e o WDO só com correção.** Treinando com todos os pregões anteriores e testando cada dia de 03/11 a 04/12, a logística do WIN erra 6,6 pontos a menos que o melhor chute de cada dia (erro-padrão entre dias de 1,09), em 20 de 23 dias; com o HAR, 7,6 pontos, em 22 dias. A do WDO ganha só 0,6 ponto (erro-padrão de 0,99), em 11 dias: erra demais nos dias calmos, por ter aprendido com 50% de agitados. Com o intercepto corrigido pela frequência do pregão anterior, ganha 1,9 ponto (erro-padrão de 0,62), em 16 dias.
- **Saber o nível do dia vale 2,5 pontos nos dois ativos:** é o quanto o melhor chute de cada dia ganha de repetir a classe do pregão anterior. Contra essa referência viável, a logística corrigida erra 4,4 (WDO) e 8,7 pontos (WIN) a menos.

![Walk-forward: ganho diário sobre o melhor chute do dia e nível previsto de minutos extremos](../figures/ch04_walk_forward.png)

---

## Apêndice técnico

**Dados.** `src/dataset.py` ganhou o alvo de contagem `negocios_fwd` (número de negócios do minuto seguinte, sem atravessar a noite nem pausas). No treino, 12.431 minutos de WDO e 12.315 de WIN; no teste, 5.628 e 5.554. A EWMA e as médias do HAR são calculadas no notebook, dentro de cada pregão.

**Modelos e métodos.**

| Seção | Método | Detalhes |
|---|---|---|
| A1, A2 | Regressão logística | `statsmodels` `logit`, erros-padrão HAC (5 defasagens); teste de razão de verossimilhança |
| A3 | Logística multinomial | `statsmodels` `MNLogit` (referência) e `LogisticRegression` do scikit-learn sem penalização (softmax); sobe × cai: logística com teste de Wald HAC |
| A4 | LDA | fórmula da fronteira com uma feature e `LinearDiscriminantAnalysis`; gráfico de Fisher com `transform` |
| A5 | Limiar e ROC | `roc_curve`, `roc_auc_score`; limiares de 0,03 a 0,5 |
| A6 | Caso-controle | 1 controle por caso e correção do intercepto; 50 amostras por proporção (1 a 15 controles por caso); média dos coeficientes em 50 sorteios 1:1; teste de especificação com os quadrados das medidas de \|retorno\| (HAC) |
| A7 | Comparação | `QuadraticDiscriminantAnalysis`, `GaussianNB`, naive Bayes com histograma (20 faixas por quantis, suavização de Laplace, implementado no notebook), KNN com K escolhido na validação; 100 amostras por tamanho de treino |
| A8 | Poisson | `statsmodels` `glm` com família Poisson; erros-padrão usuais e HAC; dispersão = qui-quadrado de Pearson / graus de liberdade |
| A9 | EWMA e HAR | `ewm(halflife=h)` e médias móveis de 5 e 30 minutos por pregão; meia-vida de 1 a 60 minutos escolhida pela AUC na validação |
| A10 | Recalibração | correção de intercepto pela frequência dos 5 pregões anteriores (e do anterior, no walk-forward); ajuste de nível ideal com `brentq`; `log_loss`, `brier_score_loss` e inclinação de calibração |
| A11 | Incerteza | diferença de erro minuto a minuto; bootstrap por blocos de pregão (2.000 sorteios); walk-forward com janela expansiva, a partir do 10º pregão, com os limiares refeitos em cada janela |

**Bibliotecas.** statsmodels 0.15.0, scikit-learn 1.9.1, scipy 1.16.3, pandas 2.3.3, numpy 2.5.5, matplotlib 3.11.2. Sementes fixas em todos os sorteios.

**Verificações feitas.**
- A fronteira do LDA calculada pela fórmula dá probabilidade de 0,500 no LDA do scikit-learn.
- Trocar a classe de referência da multinomial não muda nenhuma probabilidade prevista.
- O teste do novo alvo `negocios_fwd` falha quando a defasagem é trocada de propósito (teste de mutação).
- Todas as escolhas (limiares dos alvos, K do KNN, meia-vida da EWMA) usam só o treino; no walk-forward, só os pregões anteriores ao dia testado.
- O ajuste de nível ideal reproduz exatamente a frequência realizada e mantém a inclinação de calibração, como deve uma correção só de intercepto.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

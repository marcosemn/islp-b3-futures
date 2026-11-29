# Cap. 4: Classificação aplicada a WDO e WIN

**Amostra:** 27 pregões, de 20/10 a 27/11/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Treino de 20/10 a 16/11 (19 pregões) e teste de 17/11 a 27/11 (8 pregões); a validação *walk-forward* testa cada dia de 03/11 a 27/11. **Versão:** 29/11/2026. **Detalhamento e código:** [notebook do cap. 4](../notebooks/ch04_classification.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#classificação-islp-cap-4).

---

## Perguntas respondidas

**1. Os classificadores do capítulo separam os minutos agitados dos calmos melhor que um chute?**
Sim. Sem nenhuma escolha feita olhando o teste, a logística erra 39,8% (WDO) e 38,5% (WIN), contra 45,0% e 48,3% do melhor chute constante. Sorteando pregões inteiros, o ganho fica 2,3 e 3,5 erros-padrão acima de zero. Num teste por dia, o WIN ganha do melhor chute de cada dia em 15 de 18 dias; o WDO só ganha com o intercepto corrigido pela frequência recente ([A2](#a2-logística-múltipla-e-confusão), [A10](#a10-recalibração) e [A11](#a11-incerteza-das-comparações)).

**2. Para um evento raro (o 5% de minutos mais agitados), o limiar padrão de 0,5 serve?**
Não. Com 0,5, o modelo identifica 8% (WDO) e 4% (WIN) dos minutos extremos, e no WDO erra mais que dizer "nunca é extremo". Baixando o limiar para 0,10, identifica 48% no WDO, ao custo de marcar 23% dos minutos. A escolha depende do custo de cada erro ([A5](#a5-tipos-de-erro-limiar-e-roc)).

**3. Algum método de classificação é claramente melhor que os outros nestes dados?**
Não entre os melhores: logística, LDA e KNN ficam a menos de 0,4 ponto um do outro no alvo `agitado`. Com muitos dados, QDA e naive Bayes normal ficam de 2 a 5 pontos atrás, uma diferença maior que o acaso; com poucos, o naive Bayes ganha. O que mais melhora a previsão não é o método, e sim a feature: uma média do \|retorno\| dos últimos 30 minutos já faz o trabalho das 9 features ([A7](#a7-comparação-dos-métodos), [A9](#a9-a-referência-de-volatilidade-ewma-e-har) e [A11](#a11-incerteza-das-comparações)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 e 3.** As 9 features e a divisão por data vêm de `src/dataset.py`. Os alvos são do minuto seguinte: `agitado` (\|retorno\| acima da mediana do treino), `extremo` (acima do percentil 95 do treino; 5% do treino), `direcao` (sobe, parado, cai) e `negocios_fwd` (número de negócios).
2. **Os limiares dos alvos vêm do treino.** Por isso, no teste, que foi mais agitado, 55% (WDO) e 52% (WIN) dos minutos são "agitados", e no WDO 11,3% são "extremos".
3. **O teste só mede desempenho.** Os únicos parâmetros escolhidos, o K do KNN e a meia-vida da EWMA, são escolhidos numa validação dentro do treino (os primeiros 70% dos pregões do treino ajustam, o restante valida).
4. **A referência é o melhor chute constante** no teste (prever sempre a mesma classe), a mais exigente possível para um chute. No walk-forward, entram duas: o melhor chute de cada dia, que é inalcançável, e a classe mais frequente no pregão anterior, que daria para usar em tempo real.
5. **Erros-padrão HAC nos testes de coeficientes.** As exceções estão indicadas: o teste de razão de verossimilhança e a comparação caso-controle usam os erros-padrão usuais.
6. **A logística é estimada sem penalização**, por máxima verossimilhança, como no livro.
7. **A amostragem caso-controle é testada só no WIN.** É uma demonstração do método, não uma escolha de modelo.
8. **Minutos não são independentes.** As tabelas de desempenho das seções 1 a 10 mostram só as taxas de erro; a incerteza das comparações vem de bootstrap por blocos de pregão e de um teste por dia (A11). *Testado:* com 22 pregões, o ranking de alguns métodos era outro (A7).

---

## Achados

### A1. Regressão linear × logística
- **A regressão linear prevê probabilidades impossíveis:** 9% (WDO) e 15% (WIN) das previsões para `extremo` ficam abaixo de zero. Com três classes, a codificação decide a resposta: trocar a ordem dos números muda a previsão de 99,9% a 100% dos minutos.
- **A chance de o próximo minuto ser agitado cresce com o \|retorno\| atual:** cada bp a multiplica por 1,18 (WDO) e 1,11 (WIN). No WDO, a probabilidade vai de 40% (minuto parado) a 61% (5 bps) e 78% (10 bps).
- *Limitação:* a curva em S exagera no 1% de minutos mais agitados do WIN (93% previstos contra 79% observados no treino).

![Logística × regressão linear e a log-verossimilhança](../figures/ch04_logistica.png)

### A2. Logística múltipla e confusão
- **Importam as mesmas features do cap. 3:** \|retorno\| atual e defasado, volume e horário (p-valor ≈ 0). Das 8 features de direção nos dois ativos, 6 têm p-valor entre 0,21 e 0,94; as outras duas, no WIN, têm efeito pequeno e não passam na correção de Bonferroni.
- **No teste, de 5 a 10 pontos abaixo do chute:** 39,8% contra 45,0% (WDO) e 38,5% contra 48,3% (WIN).
- **Confusão:** sozinho, o coeficiente do volume é 0,56 (WDO) e 0,74 (WIN); com as outras features, 0,24 e 0,28, porque o volume anda junto com o \|retorno\| e com o horário. Ao contrário do cap. 3, em que o alvo era o \|retorno\| em bps, aqui o volume continua significativo.

### A3. Direção do próximo minuto
- **O teste conjunto da multinomial é significativo (p-valor ≈ 0), mas por intensidade:** os coeficientes de "cai" e de "sobe" contra "parado" são quase iguais. O que eles separam é "o preço se moveu" de "ficou parado".
- **Só sobe × cai, há reversões no treino nos dois ativos, e as duas passam na correção de Bonferroni.** No WDO, do retorno (coeficiente de `ret` de −0,033 por bp, p-valor < 0,0001), compatível com o *bid-ask bounce* (Roll, 1984). No WIN, do fluxo (coeficiente de `imbalance` de −0,52, p-valor 0,001); com 22 pregões, esse p-valor era 0,008 e não passava.
- **No teste, nenhuma das duas ajuda:** 53,9% de erro contra 54,5% do chute no WDO e 50,9% contra 51,4% no WIN, menos de 1 erro-padrão. Com 22 pregões, a vantagem do WIN era de 1,8 ponto; com 27, caiu para 0,4.
- **Referência e softmax dão as mesmas probabilidades** (diferença máxima de 0,0009), confirmando que só os coeficientes dependem da classe de referência.

### A4. Análise discriminante (LDA)
- **As hipóteses do LDA falham, e mesmo assim ele quase coincide com a logística.** O \|retorno\| é muito assimétrico (assimetria de 2,6 a 4,1) e varia 1,5 a 1,6 vez mais antes de minutos agitados. Ainda assim, a fronteira com uma feature fica em 2,41 bps (WDO) e 3,82 bps (WIN), contra 2,33 e 3,66 da logística, e com 9 features a correlação do log da chance entre os dois no teste é 0,997 e 0,996.
- **Com classes do mesmo tamanho, a fronteira do LDA é a média da feature.** Num alvo artificial, separado pela mediana, isso põe a fronteira longe do lugar certo (3,82 contra 2,54 bps), e o LDA erra 16% no treino, enquanto a logística separa as classes e tem o coeficiente explodindo (2.252, com erro-padrão de 2.129).
- **Matriz de confusão (`agitado`, limiar 0,5):** sensibilidade de 70,0% (WDO) e 61,7% (WIN), especificidade de 49,0% e 61,3%. No WDO, o LDA marca agitação em 61% dos minutos, quando 55% foram agitados.
- **Gráfico de Fisher:** as três classes de direção se sobrepõem por inteiro.

![Distribuição do \|retorno\| em cada classe e as fronteiras](../figures/ch04_lda_1d.png)

![Direções discriminantes de Fisher](../figures/ch04_fisher.png)

### A5. Tipos de erro, limiar e ROC
- **O limiar de 0,5 é inútil para o evento raro:** identifica 7,7% (WDO) e 4,2% (WIN) dos minutos extremos. No WDO, erra 11,6%, mais que dizer "nunca é extremo" (11,3%).
- **Baixar o limiar troca um erro pelo outro:** no WDO, com 0,10, o modelo pega 48% dos extremos e marca 23% dos minutos; com 0,05, pega 74% e marca 46%. A precisão com 0,10 é de 23%, o dobro da frequência de extremos.
- **A ordenação funciona; o nível, não necessariamente.** A AUC é 0,72 (WDO) e 0,77 (WIN) para `extremo` (0,63 e 0,65 para `agitado`). Mas no WDO o teste teve 11,3% de minutos extremos, mais que o dobro do treino, e o modelo previu em média 8,4%.

![Erros conforme o limiar e curvas ROC](../figures/ch04_limiar_roc.png)

### A6. Amostragem caso-controle
- **Com o intercepto corrigido, o modelo com 1 controle por caso acerta o nível:** 5,3% de extremos previstos no treino, contra 5,0% reais (37% sem a correção).
- **As features não precisam de correção, mas perdem precisão:** o erro-padrão médio é 1,93 vez o de todos os minutos com 1 controle por caso, 1,26 vez com 5 e 1,10 vez com 10. Só 1 das 9 diferenças em relação ao modelo completo passa de 2 erros-padrão (2,96, um pouco acima do limite de Bonferroni para 9 comparações).

### A7. Comparação dos métodos
- **Com poucos dados, o naive Bayes ganha.** Com 30 minutos de treino, ele erra 44,3% (WDO) e 42,8% (WIN), à frente de todos os outros; no WDO, é o único abaixo do chute. As features não são independentes dentro das classes (correlações de 0,22 a 0,48), e mesmo assim, com poucos dados, o viés dessa hipótese custa menos que a variância que ela economiza.
- **Com milhares de minutos, logística e LDA passam à frente:** com o treino inteiro, o LDA erra 39,4% (WDO) e 38,5% (WIN), e o naive Bayes normal fica 2,6 e 4,0 pontos atrás. A QDA não compensa em nenhum tamanho. Com 22 pregões, os métodos ficavam a menos de 1 ponto um do outro com muitos dados: essa ordem depende do período de teste.
- **No teste completo:** no `agitado`, AUC de 0,614 a 0,654; no `extremo`, de 0,699 (LDA no WDO) a 0,794 (QDA no WIN).
- **Sem sinal, modelos mais livres inventam padrões:** na direção, QDA e naive Bayes erram 59% a 62% no WDO, contra 54,5% do chute, porque preveem "parado" em 17% a 28% dos minutos quando só 10% ficaram parados.

![Erro no teste conforme o tamanho do treino](../figures/ch04_tamanho_amostra.png)

### A8. Regressão de Poisson
- **Sobredispersão extrema:** a variância do número de negócios por minuto é 891 (WDO) e 5.784 (WIN) vezes a média; a Poisson supõe 1. Os erros-padrão da Poisson ficam de 21 a 66 vezes menores que os HAC. Com HAC, o \|retorno\| atual não afeta o número de negócios seguinte no WIN (p-valor 0,15).
- **Leitura multiplicativa:** 10% mais negócios no minuto atual indicam cerca de 5% mais no seguinte; a última faixa do dia tem 0,48 (WDO) e 0,47 (WIN) vez a atividade da primeira meia hora.
- **A regressão linear prevê melhor:** R² fora da amostra de 55,0% (WDO) e 58,5% (WIN), contra 53,2% e 57,2% da Poisson. Nenhum modelo prevê valores negativos: com contagens de centenas a milhares por minuto, esse problema do livro não aparece.

![Média × variância do número de negócios e resíduos da regressão linear](../figures/ch04_poisson.png)

### A9. A referência de volatilidade: EWMA e HAR
- **Uma média do \|retorno\| passado já faz o trabalho das 9 features.** Na intensidade do próximo minuto, a regressão só com as 3 médias do HAR (\|retorno\| atual, média de 5 e de 30 minutos) tem R² fora da amostra de 19,3% (WDO) e 14,4% (WIN), contra 15,7% e 9,8% das 9 features. Em `extremo`, a EWMA sozinha tem AUC de 0,742 e 0,806, contra 0,722 e 0,774.
- **O que falta às 9 features é memória.** Com as duas médias no modelo, a de 30 minutos domina: 0,56 (WDO) e 0,53 (WIN) no log da chance por desvio-padrão, contra 0,08 e −0,06 do \|retorno\| atual. O teste de razão de verossimilhança das duas médias dá 251 e 266, com 2 graus de liberdade. A meia-vida escolhida para a EWMA, de 30 (WDO) e 10 minutos (WIN), aponta o mesmo.
- **Somar as 9 features ao HAR acrescenta pouco:** a AUC de `agitado` vai de 0,648 a 0,652 (WDO) e de 0,665 a 0,671 (WIN).

### A10. Recalibração
- **No período de teste, o regime mudou nas próprias features.** A logística de `agitado` previu em média 56,6% (WDO) e 50,6% (WIN), perto dos 55,0% e 51,7% realizados: os \|retornos\| do teste eram maiores, e o modelo acompanhou. É mudança de covariáveis, não só de frequência.
- **Por isso, na divisão fixa, corrigir o intercepto pela frequência dos 5 pregões anteriores às vezes atrapalha.** O log-loss de `agitado` piora nos dois ativos, e o de `extremo` no WIN; só o `extremo` do WDO melhora um pouco (0,3406 para 0,3394). O erro que sobra é de forma: a inclinação de calibração de `extremo` no WDO é 0,59 (probabilidades extremas demais), e nenhuma correção de intercepto resolve isso.
- **Dia a dia, a correção ajuda.** No walk-forward, ela reduz o erro do nível diário de minutos extremos de 2,8 para 1,9 pontos (WDO) e de 2,0 para 1,4 (WIN) e melhora o log-loss em 13 e 11 dos 18 dias. Ela chega atrasada nas mudanças bruscas, como a alta de extremos de 19/11 no WDO.

### A11. Incerteza das comparações
- **Contra o chute constante, o erro-padrão honesto é 2 a 3 vezes o da fórmula que supõe minutos independentes.** Os erros da logística têm autocorrelação de só 0,08 de um minuto para o outro, mas a vantagem sobre o chute muda de um pregão para outro. Sorteando pregões inteiros (bootstrap por blocos), o erro-padrão do ganho é 2,3 (WDO) e 2,8 pontos (WIN), contra 1,0 pela fórmula que supõe minutos independentes.
- **Entre modelos parecidos, a comparação pareada é muito mais precisa.** Logística e LDA erram quase nos mesmos minutos: o erro-padrão da diferença cai de 1,03 ponto (sem parear) para 0,15 e 0,16 (pareado, com bootstrap por dia). QDA e naive Bayes normal erram de 2,2 a 5,0 pontos a mais que a logística (de 3 a 9 erros-padrão), em 7 ou 8 dos 8 dias. No WIN, as médias do HAR reduzem o erro da logística em 1,17 ponto (2,5 erros-padrão).
- **Num teste por dia, o WIN mostra sinal consistente, e o WDO só com correção.** Treinando com todos os pregões anteriores e testando cada dia de 03/11 a 27/11, a logística do WIN erra 5,9 pontos a menos que o melhor chute de cada dia (erro-padrão entre dias de 1,25), em 15 de 18 dias; com o HAR, 7,2 pontos, em 17 dias. A do WDO perde por 0,3 ponto: erra demais nos dias calmos, por ter aprendido com 50% de agitados. Com o intercepto corrigido pela frequência do pregão anterior, ganha 1,2 ponto (erro-padrão de 0,61), em 12 dias.
- **Saber o nível do dia vale de 1,4 a 2,5 pontos:** é o quanto o melhor chute de cada dia ganha de repetir a classe do pregão anterior. Contra essa referência viável, a logística corrigida erra 3,7 (WDO) e 7,7 pontos (WIN) a menos.

![Walk-forward: ganho diário sobre o melhor chute do dia e nível previsto de minutos extremos](../figures/ch04_walk_forward.png)

---

## Apêndice técnico

**Dados.** `src/dataset.py` ganhou o alvo de contagem `negocios_fwd` (número de negócios do minuto seguinte, sem atravessar a noite nem pausas). No treino, 10.733 minutos de WDO e 10.632 de WIN; no teste, 4.496 e 4.447. A EWMA e as médias do HAR são calculadas no notebook, dentro de cada pregão.

**Modelos e métodos.**

| Seção | Método | Detalhes |
|---|---|---|
| A1, A2 | Regressão logística | `statsmodels` `logit`, erros-padrão HAC (5 defasagens); teste de razão de verossimilhança |
| A3 | Logística multinomial | `statsmodels` `MNLogit` (referência) e `LogisticRegression` do scikit-learn sem penalização (softmax); sobe × cai: logística com teste de Wald HAC |
| A4 | LDA | fórmula da fronteira com uma feature e `LinearDiscriminantAnalysis`; gráfico de Fisher com `transform` |
| A5 | Limiar e ROC | `roc_curve`, `roc_auc_score`; limiares de 0,03 a 0,5 |
| A6 | Caso-controle | 1 controle por caso e correção do intercepto; 50 amostras por proporção (1 a 15 controles por caso) |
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

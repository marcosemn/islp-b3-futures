# Cap. 4: Classificação aplicada a WDO e WIN

**Amostra:** 22 pregões, de 20/10 a 19/11/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Treino de 20/10 a 10/11 (15 pregões) e teste de 11/11 a 19/11 (7 pregões). **Versão:** 28/11/2026. **Detalhamento e código:** [notebook do cap. 4](../notebooks/ch04_classification.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#classificação-islp-cap-4).

---

## Perguntas respondidas

**1. Os classificadores do capítulo separam os minutos agitados dos calmos melhor que um chute?**
Sim, com ganho modesto. A logística, sem nenhuma escolha feita olhando o teste, erra 37,7% (WDO) e 36,7% (WIN), contra 40,7% e 39,1% do melhor chute constante, com AUC de 0,67 e 0,68 ([A2](#a2-logística-múltipla-e-confusão) e [A7](#a7-comparação-dos-métodos)).

**2. Para um evento raro (o 5% de minutos mais agitados), o limiar padrão de 0,5 serve?**
Não. Com 0,5, o modelo identifica 6% (WDO) e 3% (WIN) dos minutos extremos e erra o mesmo que dizer "nunca é extremo". Baixando o limiar para 0,05, identifica 65% no WDO, ao custo de marcar 29% dos minutos. A escolha depende do custo de cada erro ([A5](#a5-tipos-de-erro-limiar-e-roc)).

**3. Algum método de classificação é claramente melhor que os outros nestes dados?**
Não. Com o treino inteiro, logística, LDA, QDA, naive Bayes e KNN ficam a até 1,5 ponto um do outro no alvo `agitado`, e o melhor muda com o alvo e o ativo. Com poucos dados, o naive Bayes ganha ([A7](#a7-comparação-dos-métodos)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 e 3.** As 9 features e a divisão por data vêm de `src/dataset.py`. Os alvos são do minuto seguinte: `agitado` (\|retorno\| acima da mediana do treino), `extremo` (acima do percentil 95 do treino; 5% do treino), `direcao` (sobe, parado, cai) e `negocios_fwd` (número de negócios).
2. **Os limiares dos alvos vêm do treino.** Por isso, no teste, que foi mais calmo, só 39% a 41% dos minutos são "agitados", e no WIN só 0,97% são "extremos".
3. **O teste só mede desempenho.** O único parâmetro escolhido, o K do KNN, é escolhido numa validação dentro do treino (10 pregões ajustam, 5 validam). Diferente do cap. 2, nenhum resultado do KNN aqui é otimista por ter olhado o teste.
4. **A referência é o melhor chute constante** no teste (prever sempre a mesma classe), a mais exigente possível para um chute.
5. **Erros-padrão HAC nos testes de coeficientes.** As exceções estão indicadas: o teste de razão de verossimilhança e a comparação caso-controle usam os erros-padrão usuais.
6. **A logística é estimada sem penalização**, por máxima verossimilhança, como no livro.
7. **A amostragem caso-controle é testada só no WIN.** É uma demonstração do método, não uma escolha de modelo.
8. **Uma única divisão treino/teste.** No cap. 2, dois pregões a mais mudaram o ranking dos modelos; o mesmo pode acontecer aqui. *Não testado neste capítulo.*

---

## Achados

### A1. Regressão linear × logística
- **A regressão linear prevê probabilidades impossíveis:** 21% (WDO) e 24% (WIN) das previsões para `extremo` ficam abaixo de zero. Com três classes, a codificação decide a resposta: trocar a ordem dos números muda a previsão de 99,9% a 100% dos minutos.
- **A chance de o próximo minuto ser agitado cresce com o \|retorno\| atual:** cada bp a multiplica por 1,18 (WDO) e 1,10 (WIN). No WDO, a probabilidade vai de 40% (minuto parado) a 60% (5 bps) e 78% (10 bps).
- *Limitação:* a curva em S exagera no 1% de minutos mais agitados do WIN (94% previstos contra 77% observados no treino).

![Logística × regressão linear e a log-verossimilhança](../figures/ch04_logistica.png)

### A2. Logística múltipla e confusão
- **Importam as mesmas features do cap. 3:** \|retorno\| atual e defasado, volume e horário (p-valor ≈ 0). As features de direção não (p-valor de 0,11 a 0,96).
- **No teste, cerca de 3 pontos abaixo do chute:** 37,7% contra 40,7% (WDO) e 36,7% contra 39,1% (WIN).
- **Confusão:** sozinho, o coeficiente do volume é 0,54 (WDO) e 0,71 (WIN); com as outras features, 0,25 e 0,26, porque o volume anda junto com o \|retorno\| e com o horário. Ao contrário do cap. 3, em que o alvo era o \|retorno\| em bps, aqui o volume continua significativo.

### A3. Direção do próximo minuto
- **O teste conjunto da multinomial é significativo (p-valor ≈ 0), mas por intensidade:** os coeficientes de "cai" e de "sobe" contra "parado" são quase iguais. O que eles separam é "o preço se moveu" de "ficou parado".
- **Só sobe × cai:** no WDO, há uma reversão no treino (coeficiente de `ret` de −0,035 por bp, p-valor < 0,0001, que sobrevive à correção de Bonferroni), compatível com o *bid-ask bounce* (Roll, 1984). No WIN, o p-valor conjunto é 0,04, e a feature mais forte (`imbalance`, p-valor 0,008) não sobrevive à correção.
- **No teste, nenhum sinal confiável:** no WDO, 54,9% de erro contra 55,0% do chute. No WIN, 49,2% contra 51,0%, cerca de 2 erros-padrão em um único período de 7 pregões.
- **Referência e softmax dão as mesmas probabilidades** (diferença máxima de 0,0005), confirmando que só os coeficientes dependem da classe de referência.

### A4. Análise discriminante (LDA)
- **As hipóteses do LDA falham, e mesmo assim ele quase coincide com a logística.** O \|retorno\| é muito assimétrico (assimetria de 2,5 a 4) e varia 1,5 a 1,6 vez mais antes de minutos agitados. Ainda assim, a fronteira com uma feature fica em 2,52 bps (WDO) e 4,13 bps (WIN), contra 2,44 e 3,96 da logística, e com 9 features a correlação do log da chance entre os dois no teste é 0,997 e 0,998.
- **Com classes do mesmo tamanho, a fronteira do LDA é a média da feature.** Num alvo artificial, separado pela mediana, isso põe a fronteira longe do lugar certo (4,13 contra 2,67 bps), e o LDA erra 16% no treino, enquanto a logística separa as classes e tem o coeficiente explodindo (2.774, com erro-padrão de 3.118).
- **Matriz de confusão (`agitado`, limiar 0,5):** sensibilidade de 62,5% (WDO) e 59,2% (WIN), especificidade de 61,6% e 66,0%. O LDA marca agitação em 48% e 44% dos minutos, quando só 41% e 39% foram agitados: aprendeu num período mais agitado.
- **Gráfico de Fisher:** as três classes de direção se sobrepõem por inteiro.

![Distribuição do \|retorno\| em cada classe e as fronteiras](../figures/ch04_lda_1d.png)

![Direções discriminantes de Fisher](../figures/ch04_fisher.png)

### A5. Tipos de erro, limiar e ROC
- **O limiar de 0,5 é inútil para o evento raro:** identifica 5,9% (WDO) e 2,6% (WIN) dos minutos extremos.
- **Baixar o limiar troca um erro pelo outro:** no WDO, com 0,10, o modelo pega 34% dos extremos e marca 9,4% dos minutos; com 0,05, pega 65% e marca 29%. A precisão com 0,05 é de 10,6%, mais que o dobro da frequência de extremos.
- **A ordenação funciona; o nível, não necessariamente.** A AUC é 0,78 para `extremo` nos dois ativos (0,67 e 0,68 para `agitado`). Mas no WIN o modelo prevê em média 3,4% de chance de extremo, e só 0,97% dos minutos do teste foram extremos.

![Erros conforme o limiar e curvas ROC](../figures/ch04_limiar_roc.png)

### A6. Amostragem caso-controle
- **Com o intercepto corrigido, o modelo com 1 controle por caso acerta o nível:** 5,3% de extremos previstos no treino, contra 5,0% reais (38% sem a correção).
- **As features não precisam de correção, mas perdem precisão:** o erro-padrão médio é 1,93 vez o de todos os minutos com 1 controle por caso, 1,27 vez com 5 e 1,11 vez com 10. Só 1 das 9 diferenças em relação ao modelo completo passa de 2 erros-padrão.

### A7. Comparação dos métodos
- **Com poucos dados, o naive Bayes ganha.** Com 30 minutos de treino, ele quase empata com o chute, enquanto os outros ficam 4 a 6 pontos acima; com 100, já fica abaixo do chute. As features não são independentes dentro das classes (correlações de 0,22 a 0,48), e mesmo assim o viés dessa hipótese custa menos que a variância que ela economiza.
- **A partir de 1.000 minutos, as diferenças quase somem:** todos os métodos ficam entre 37,2% e 38,2% (WDO) e entre 36,1% e 36,7% (WIN).
- **No teste completo, nenhum domina:** no `agitado`, AUC de 0,658 a 0,680; no `extremo`, de 0,731 (LDA no WIN) a 0,804 (KNN no WIN).
- **Sem sinal, modelos mais livres inventam padrões:** na direção, QDA e naive Bayes erram 65% a 67% no WDO, contra 55,0% do chute, porque preveem "parado" em 42% a 47% dos minutos quando só 14% ficaram parados.

![Erro no teste conforme o tamanho do treino](../figures/ch04_tamanho_amostra.png)

### A8. Regressão de Poisson
- **Sobredispersão extrema:** a variância do número de negócios por minuto é 909 (WDO) e 5.755 (WIN) vezes a média; a Poisson supõe 1. Os erros-padrão da Poisson ficam de 18 a 67 vezes menores que os HAC. Com HAC, o \|retorno\| atual não afeta o número de negócios seguinte no WIN (p-valor 0,50).
- **Leitura multiplicativa:** 10% mais negócios no minuto atual indicam cerca de 5% mais no seguinte; a última faixa do dia tem 0,44 (WDO) e 0,46 (WIN) vez a atividade da primeira meia hora.
- **A regressão linear prevê melhor:** R² fora da amostra de 51,4% (WDO) e 57,3% (WIN), contra 48,4% e 56,4% da Poisson. Nenhum modelo prevê valores negativos: com contagens de centenas a milhares por minuto, esse problema do livro não aparece.

![Média × variância do número de negócios e resíduos da regressão linear](../figures/ch04_poisson.png)

---

## Apêndice técnico

**Dados.** `src/dataset.py` ganhou o alvo de contagem `negocios_fwd` (número de negócios do minuto seguinte, sem atravessar a noite nem pausas). No treino, 8.469 minutos de WDO e 8.392 de WIN; no teste, 3.962 e 3.923.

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

**Bibliotecas.** statsmodels 0.15.0, scikit-learn 1.9.1, scipy 1.16.3, pandas 2.3.3, numpy 2.5.5, matplotlib 3.11.2. Sementes fixas em todos os sorteios.

**Verificações feitas.**
- A fronteira do LDA calculada pela fórmula dá probabilidade de 0,500 no LDA do scikit-learn.
- Trocar a classe de referência da multinomial não muda nenhuma probabilidade prevista.
- O teste do novo alvo `negocios_fwd` falha quando a defasagem é trocada de propósito (teste de mutação).
- Todas as escolhas (limiares dos alvos, K do KNN) usam só o treino.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

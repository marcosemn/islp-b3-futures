# Cap. 13: Testes múltiplos aplicados a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Todas as escolhas usam o treino (20/10 a 19/11, 22 pregões); o teste (23/11 a 04/12, 10 pregões) só confere. **Versão:** 15/12/2026. **Detalhamento e código:** [notebook do cap. 13](../notebooks/ch13_multiple_testing.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#testes-múltiplos-islp-cap-13).

---

## Perguntas respondidas

**1. A reversão de 1 minuto do WDO, escolhida antes deste capítulo, é significativa?**
Sim, como hipótese única. A regra que segue o retorno do último minuto por 1 minuto perde 65,74 bps por pregão no treino, com t de −3,9085 nos 22 resultados diários (p de 0,0008): a regra contrária, a reversão, ganharia antes do custo. O teste tinha poder para vê-la: com 22 pregões, 80% de poder a 5% exige um Sharpe diário de 0,63, ou 49,42 bps por pregão com o desvio-padrão dessa regra. No WIN, a mesma regra não mostra nada (t de 0,2817) ([A1](#a1-um-teste-a-reversão-de-1-minuto-do-wdo-notebook-seção-1)).

**2. Entre 136 regras, quantas passariam por acaso?**
Cerca de 6, e alguma passaria quase sempre. As 136 regras (17 sinais × 4 horizontes × 2 ativos) foram testadas também em 1.000 placebos, em que os sinais de cada pregão encontram os retornos de outro e nenhuma regra funciona. Nos placebos, 6,31 regras têm p < 5% em média, e em 0,931 deles pelo menos uma passa. Nos dados, são 18: há algum efeito no conjunto, e a pergunta é onde ([A2](#a2-o-desafio-dos-testes-múltiplos-notebook-seção-2)).

**3. Os minutos podem ser tratados como observações independentes, como no livro?**
Não, a partir do horizonte de 5 minutos. Com o t que trata cada minuto como uma observação, os placebos dão p < 5% em 5,08, 6,98 e 7,44 das 34 regras de 5, 15 e 30 minutos, em vez de 1,7, e a FWER depois do Bonferroni fica em 0,969. O resultado de minutos vizinhos compartilha retornos, e os sinais lentos quase não mudam de um minuto para o outro. As "descobertas" por minutos são justamente de sinais lentos com horizonte longo: soma_ret_30 com h = 30 tem t de 5,3195 por minutos e de 1,0588 por pregões. A reamostragem do livro, que embaralha minutos, herda o problema ([A2](#a2-o-desafio-dos-testes-múltiplos-notebook-seção-2), [A3](#a3-fwer-bonferroni-e-holm-notebook-seção-3) e [A6](#a6-p-valores-e-fdr-por-reamostragem-notebook-seção-6)).

**4. Quantas regras sobrevivem com a FWER controlada?**
Duas pelo Holm e pelo Bonferroni, e três pelo máximo de t reamostrado, todas a reversão de curto prazo do WDO. Com os p-valores por pregões, Holm e Bonferroni rejeitam ret com h = 5 e soma_ret_5 com h = 1 (p ajustados de 0,0280 e 0,0276), e a FWER medida nos placebos é de 0,021. A reversão de 1 minuto, com p de 0,0008 sozinha, tem p ajustado de 0,1083 pelo Holm entre as 136. O máximo de t, que usa a correlação entre as regras, também a rejeita, com p ajustado de 0,0424 ([A3](#a3-fwer-bonferroni-e-holm-notebook-seção-3) e [A6](#a6-p-valores-e-fdr-por-reamostragem-notebook-seção-6)).

**5. Que horas do pregão diferem em volatilidade, e um contraste escolhido depois de ver os dados passa?**
As manhãs são mais voláteis que as tardes: com a FWER a 5%, 25 dos 45 pares de horas diferem no WDO na comparação pareada por pregão, contra 19 pelo Tukey do livro, que trata as horas como grupos independentes. A corcova das 10h e 11h no WIN, a abertura de Nova York escolhida depois de ver as médias, não passa no Scheffé (p de 0,6470 no livro e de 0,2196 pareado), mas se confirma nos 10 pregões de teste (t de 4,1451, p de 0,0025) ([A4](#a4-tukey-e-scheffé-notebook-seção-4)).

**6. O que a FDR acrescenta?**
Poder, ao preço de algumas falsas descobertas. Com q = 0,1 e p-valores por pregões, o Benjamini-Hochberg descobre 6 regras: a reversão de curto prazo do WDO (3 regras) e três de fluxo, todas na direção contrária. Numa simulação com a verdade conhecida (14 efeitos de Sharpe diário de 0,5 entre 136 regras), ele acha 0,322 dos efeitos com FDR de 0,062, contra 0,153 do Holm ([A5](#a5-fdr-e-benjamini-hochberg-notebook-seção-5)).

**7. A reamostragem muda a resposta?**
Por pregões, não: a permutação de pregões dá p-valores com correlação de 0,997 com os do t por pregões (nos log), e o algoritmo 13.4 chega às mesmas 6 descobertas do Benjamini-Hochberg. O ganho está no máximo de t, que corta em 3,854 em vez dos 4,24 do Bonferroni. Embaralhar minutos, como no livro, dá um corte de 3,509 para o máximo de |t|, enquanto a nula verdadeira, medida nos placebos, tem 12,512 ([A6](#a6-p-valores-e-fdr-por-reamostragem-notebook-seção-6)).

**8. As descobertas se repetem fora da amostra?**
Na direção, sim; no tamanho e na significância, não. As 6 descobertas por pregões mantêm a direção nos 10 pregões de teste, com t médio de 0,744, mas nenhuma tem p < 5%, e o resultado mediano do teste é 0,556 do treino. A reversão de 1 minuto rende −48,485 bps por pregão no teste (t de −1,799). Nas 136 regras, a correlação entre o t de treino e o de teste é de 0,171 ([A7](#a7-as-descobertas-no-período-de-teste-notebook-seção-7)).

**9. As descobertas pagam o custo?**
As do WDO, não. Com meio tick por unidade negociada, a reversão de 1 minuto paga 265,82 bps por pregão de custo contra 65,74 de resultado bruto, porque negocia 581,45 unidades de posição por pregão. Das 6 descobertas, só imbalance_l2 do WIN com h = 15 fica positiva: 12,19 bps por pregão no treino e 1,91 no teste ([A8](#a8-o-custo-de-meio-tick-notebook-seção-8)).

**10. Que efeito esta amostra consegue ver?**
Com 22 pregões e 136 regras, só efeitos com Sharpe diário perto de 1. As 136 regras correlacionadas valem 54,26 testes independentes pelo corte do máximo de t, e 80% de poder com esse corte exige Sharpe diário de 1,02 (51,95 bps por pregão numa regra de desvio-padrão mediano), contra 0,63 com um teste só. O |t| > 3 de Harvey, Liu e Zhu equivale a 7,33 testes: aqui, frouxo demais ([A9](#a9-o-maior-t-e-o-efeito-que-se-consegue-ver-notebook-seção-9)).

---

## Premissas

1. **As regras:** 17 features com sinal (8 de retorno: ret, ret_l1, ret_l2, soma_ret_5, soma_ret_15, soma_ret_30, ret_dia e dist_vwap; 5 de fluxo: imbalance, imbalance_l1, imbalance_l2, imbalance_5 e imbalance_sem_diretos; 4 do outro ativo: ret_outro, ret_outro_l1, ret_outro_l2 e imbalance_outro), 4 horizontes (1, 5, 15 e 30 minutos) e 2 ativos. Em cada minuto do conjunto de modelagem, o sinal é +1, −1 ou 0, o sinal da feature; nos outros minutos, 0.
2. **A posição e o resultado:** com o horizonte h, a posição é a média dos últimos h sinais (cada sinal abre 1/h de unidade por h minutos) e zera no fim do pregão. O resultado do pregão é a soma, em cada minuto, do sinal vezes a média dos h log-retornos de 1 minuto seguintes, em bps, dentro do pregão (das 9h às 18h29). Os retornos que atravessam uma pausa de mais de 5 minutos valem zero.
3. **Os dois p-valores:** o do livro, com a média dos produtos sinal × retorno seguinte em todos os minutos de treino e o erro-padrão de observações independentes (normal); e o recomendado, o t dos 22 resultados diários, com 21 graus de liberdade. Os testes são bilaterais.
4. **Os placebos:** 1.000 sorteios dos 22 pregões de treino sem pontos fixos; em cada um, os sinais de cada pregão encontram os retornos de outro. O mesmo sorteio vale para as 136 regras.
5. **Os procedimentos:** Bonferroni e Holm com α = 0,05; Benjamini-Hochberg com q = 0,1 e 0,2; p-valores ajustados e q-valores como no `multipletests` do statsmodels. Os empates no corte contam como rejeição.
6. **A verdade conhecida:** 14 regras sorteadas uma vez; em cada placebo, soma-se aos resultados diários de cada uma δ vezes o seu desvio-padrão diário no treino, com δ = 0,5 e 1,0.
7. **Tukey e Scheffé:** o log da volatilidade realizada de cada hora (0,5·log da média dos log-retornos de 1 minuto ao quadrado, das 9h às 18h; a última hora tem meia hora), nos 21 pregões de treino sem 26/10. Livro: `pairwise_tukeyhsd` e o Scheffé pela F com os graus de liberdade da ANOVA de um fator. Pareado: o t das 21 diferenças de cada par, com Bonferroni, Holm e o máximo de t por 10.000 reamostras de pregões centradas na média; o Scheffé pelo T² de Hotelling. O contraste é (10h + 11h)/2 − (9h + 12h)/2.
8. **A reamostragem:** B = 10.000 nas duas versões. Embaralhando minutos (o livro): cada minuto de treino recebe os retornos seguintes de outro minuto de treino sorteado. Permutando pregões: os sinais de um pregão sorteado com os retornos de cada pregão, com permutações quaisquer. Nas duas, o mesmo sorteio vale para as 136 regras, e o p-valor é (1 + contagem)/(B + 1). O máximo de t é em degraus; o algoritmo 13.4 escolhe o corte com mais descobertas e FDR estimada até q.
9. **O teste:** 10 pregões; a direção de cada regra é o sinal do t por pregões no treino.
10. **O custo:** meio tick por unidade de posição negociada (0,5 ponto no WDO e 5 pontos no WIN), em bps do preço médio de fechamento das barras do pregão. O giro soma as mudanças de posição em módulo, inclusive a abertura e o fechamento. As taxas da B3 e da corretora ficam de fora.
11. **O poder:** o t de um efeito com Sharpe diário S segue uma t não central com 21 graus de liberdade e parâmetro S·√22. O número efetivo de testes é 0,05 dividido pelo p-valor por teste do corte.

---

## Achados

### A1. Um teste: a reversão de 1 minuto do WDO (notebook, seção 1)
- **A reversão passa como hipótese única:** seguir o retorno do último minuto perde 65,74 bps por pregão no treino, com desvio-padrão diário de 78,90. O t por pregões é de −3,9085 (p de 0,0008), e o t por minutos, de −3,6880 (p de 0,0002): com h = 1, os dois concordam.
- **O teste tinha poder:** com 22 pregões, 80% de poder a 5% exige um Sharpe diário de 0,63, o que dá 49,42 bps por pregão com o desvio-padrão do WDO.
- **No WIN, nada:** 13,25 bps por pregão, com t de 0,2817. Com desvio-padrão diário de 220,57 bps, o efeito mínimo detectável é de 138,17 bps por pregão.

### A2. O desafio dos testes múltiplos (notebook, seção 2)
- **Por pregões, há excesso de p-valores baixos:** 18 das 136 regras têm p < 5%, contra 6,31 em média nos placebos e 6,8 esperadas ao acaso.
- **Num mundo sem efeito, alguma regra passa quase sempre:** em 0,931 dos placebos, pelo menos uma regra tem p < 5% por pregões; com 136 testes independentes, seriam 0,9991.
- **O t por minutos falha com horizontes de 5 minutos ou mais:** nos placebos, dá p < 5% em 1,74 das 34 regras de 1 minuto, mas em 5,08, 6,98 e 7,44 das de 5, 15 e 30 minutos. Por pregões, de 1,53 a 1,64 em todos os horizontes.
- **Nos dados, o t por minutos dá 33 regras com p < 5%,** contra 21,24 nos placebos.

![p-valores das regras e rejeições no placebo](../figures/ch13_desafio.png)

### A3. FWER: Bonferroni e Holm (notebook, seção 3)

| p-valor | Método | Rejeições nos dados | FWER nos placebos |
|---|---|---|---|
| t por minutos | sem correção | 33 | 1,000 |
| t por minutos | Bonferroni | 5 | 0,969 |
| t por minutos | Holm | 5 | 0,969 |
| t por pregões | sem correção | 18 | 0,931 |
| t por pregões | Bonferroni | 2 | 0,021 |
| t por pregões | Holm | 2 | 0,021 |

- **Por pregões, sobram 2 regras, ambas a reversão de curto prazo do WDO:** ret com h = 5 (p ajustado de 0,0280) e soma_ret_5 com h = 1 (0,0276), com resultado médio negativo.
- **A reversão de 1 minuto tem p ajustado de 0,1083 pelo Holm:** a mesma regra que passa sozinha (A1) não passa quando achada entre 136.
- **Por minutos, as 5 do Holm incluem 4 de sinais lentos com horizonte longo:** soma_ret_30 e ret_dia com h = 15 e 30. A soma_ret_30 com h = 30 tem t de 5,3195 por minutos e de 1,0588 por pregões; a ret_dia com h = 30, de −5,1250 e −0,7302. Por pregões, as quatro têm p ajustado de 1,0000.

### A4. Tukey e Scheffé (notebook, seção 4)

| Versão | Método | Corte de \|t\| | Pares rejeitados, WDO | Pares rejeitados, WIN |
|---|---|---|---|---|
| Livro: grupos independentes | sem correção | 1,972 | 27 | 31 |
| Livro: grupos independentes | Bonferroni | 3,309 | 19 | 24 |
| Livro: grupos independentes | Holm | | 21 | 24 |
| Livro: grupos independentes | Tukey | 3,200 | 19 | 24 |
| Por pregões: diferenças pareadas | sem correção | 2,086 | 35 | 36 |
| Por pregões: diferenças pareadas | Bonferroni | 3,804 | 25 | 25 |
| Por pregões: diferenças pareadas | Holm | | 27 | 28 |
| Por pregões: diferenças pareadas | máximo de t (bootstrap de pregões) | 4,036 (WDO) e 4,197 (WIN) | 25 | 24 |

- **Parear tira o nível do dia:** o erro-padrão da diferença pareada é 0,661 do de grupos independentes no WDO e 0,71 no WIN (mediana dos 45 pares).
- **O máximo de t pareado corta acima do Bonferroni:** com 21 pregões, o t reamostrado tem caudas mais pesadas que a t de Student com 20 graus de liberdade.
- **As manhãs são mais voláteis que as tardes:** as horas das 9h às 12h ficam acima das da tarde em quase todos os pares rejeitados.
- **O contraste (10h + 11h)/2 − (9h + 12h)/2:**

| | WDO | WIN |
|---|---|---|
| Contraste no treino | 0,0072 | 0,1906 |
| Livro: t (p sem correção; p de Scheffé) | 0,0962 (0,9234; 1,0000) | 2,6275 (0,0093; 0,6470) |
| Pareado: t (p sem correção; p de Hotelling) | 0,1811 (0,8581; 1,0000) | 4,9035 (0,0001; 0,2196) |
| Teste: contraste, t (p) | 0,0107, 0,2818 (0,7845) | 0,2034, 4,1451 (0,0025) |

Os cortes de |t| a 5% são de 4,164 pelo Scheffé e de 6,477 pelo Hotelling.

![Pares de horas com volatilidade diferente](../figures/ch13_tukey.png)

### A5. FDR e Benjamini-Hochberg (notebook, seção 5)
- **Descobertas:** por pregões, 6 com q = 0,1 e 10 com q = 0,2, com chance de alguma descoberta nos placebos de 0,058 e 0,111. Por minutos, 21 e 36, com 0,987 e 0,994.
- **As 6 descobertas por pregões (q = 0,1), todas com resultado médio negativo:**

| Ativo | Sinal | h | t por pregões | q-valor por pregões | q-valor por minutos |
|---|---|---|---|---|---|
| WDO | ret | 1 | −3,9085 | 0,0366 | 0,0077 |
| WDO | ret | 5 | −4,4770 | 0,0141 | 0,0696 |
| WDO | soma_ret_5 | 1 | −4,4861 | 0,0141 | 0,0540 |
| WDO | imbalance | 5 | −3,6798 | 0,0474 | 0,3102 |
| WDO | imbalance_sem_diretos | 5 | −3,5720 | 0,0489 | 0,2851 |
| WIN | imbalance_l2 | 15 | −3,2284 | 0,0913 | 0,1148 |

- **As 21 descobertas por minutos são quase todas de horizonte longo** (2 de 1 minuto, 4 de 5, 8 de 15 e 7 de 30); só 3 também são descobertas por pregões.
- **A verdade conhecida (122 regras sem efeito e 14 com efeito, média de 1.000 placebos):**

| Sharpe diário do efeito | Método | Falsas (V) | Verdadeiras (S) | FWER | FDR | Poder |
|---|---|---|---|---|---|---|
| 0,5 | sem correção | 5,672 | 8,863 | 0,918 | 0,332 | 0,633 |
| 0,5 | Bonferroni | 0,029 | 2,134 | 0,020 | 0,007 | 0,152 |
| 0,5 | Holm | 0,029 | 2,142 | 0,020 | 0,006 | 0,153 |
| 0,5 | BH, q = 0,1 | 0,653 | 4,510 | 0,221 | 0,062 | 0,322 |
| 0,5 | BH, q = 0,2 | 2,074 | 5,991 | 0,426 | 0,130 | 0,428 |
| 1,0 | sem correção | 5,672 | 13,334 | 0,918 | 0,257 | 0,952 |
| 1,0 | Bonferroni | 0,029 | 8,554 | 0,020 | 0,003 | 0,611 |
| 1,0 | Holm | 0,030 | 8,637 | 0,021 | 0,003 | 0,617 |
| 1,0 | BH, q = 0,1 | 1,200 | 12,207 | 0,401 | 0,067 | 0,872 |
| 1,0 | BH, q = 0,2 | 3,309 | 12,844 | 0,666 | 0,147 | 0,917 |

- **O Benjamini-Hochberg fica abaixo de q** (FDR de 0,062 e 0,067 com q = 0,1): ele garante q·m₀/m, com m₀ = 122, e o t por pregões é um pouco conservador.

![Benjamini-Hochberg, Holm e Bonferroni nos p-valores ordenados](../figures/ch13_bh.png)

### A6. P-valores e FDR por reamostragem (notebook, seção 6)

| p-valor | p < 5% | Bonferroni | Holm | BH, q = 0,1 | Máximo de t, em degraus | Corte do máximo de \|t\| (95%) | Algoritmo 13.4, q = 0,1: descobertas (falsas esperadas) | Algoritmo 13.4, q = 0,2: descobertas (falsas esperadas) |
|---|---|---|---|---|---|---|---|---|
| t por minutos | 33 | 5 | 5 | 21 | | | | |
| embaralhando minutos (livro) | 34 | 4 | 4 | 19 | 7 | 3,509 | 21 (2,043) | 33 (6,503) |
| t por pregões | 18 | 2 | 2 | 6 | | | | |
| permutando pregões | 19 | 2 | 2 | 7 | 3 | 3,854 | 6 (0,386) | 14 (2,603) |

- **A permutação de pregões confirma o t por pregões:** a correlação entre os log dos p-valores é de 0,997 (0,961 entre o embaralhamento de minutos e o t por minutos).
- **A nula verdadeira, medida nos placebos:** o quantil de 95% do máximo de |t| é de 3,927 por pregões, perto dos 3,854 da permutação, e de 12,512 por minutos, longe dos 3,509 do embaralhamento.
- **O máximo de t salva a reversão de 1 minuto:**

| Ativo | Sinal | h | t por pregões | Holm, pregões | Máximo de t, p ajustado |
|---|---|---|---|---|---|
| WDO | ret | 1 | −3,9085 | 0,1083 | 0,0424 |
| WDO | ret | 5 | −4,4770 | 0,0280 | 0,0121 |
| WDO | soma_ret_5 | 1 | −4,4861 | 0,0276 | 0,0118 |
| WDO | imbalance | 5 | −3,6798 | 0,1853 | 0,0739 |
| WDO | imbalance_sem_diretos | 5 | −3,5720 | 0,2375 | 0,0939 |

![O máximo de |t| reamostrado e a FDR estimada](../figures/ch13_reamostragem.png)

### A7. As descobertas no período de teste (notebook, seção 7)

| Conjunto | Regras | Mesma direção no teste | p < 5% no teste, mesma direção | t médio no teste, na direção do treino | Resultado no teste ÷ no treino (mediana) |
|---|---|---|---|---|---|
| Todas as 136 regras | 136 | 80 | 6 | 0,199 | 0,283 |
| BH q = 0,1, por minutos | 21 | 16 | 2 | 0,501 | 0,206 |
| BH q = 0,1, por pregões | 6 | 6 | 0 | 0,744 | 0,556 |
| Holm, por pregões | 2 | 2 | 0 | 0,129 | 0,113 |
| Máximo de t, permutando pregões | 3 | 3 | 0 | 0,685 | 0,178 |

- **A correlação entre o t de treino e o de teste nas 136 regras é de 0,171.**
- **As descobertas por pregões, uma a uma:**

| Ativo | Sinal | h | t, treino | t, treino sem 26/10 | t, teste | Resultado no treino (bps/pregão) | Resultado no teste (bps/pregão) |
|---|---|---|---|---|---|---|---|
| WDO | ret | 1 | −3,908 | −5,162 | −1,799 | −65,743 | −48,485 |
| WDO | ret | 5 | −4,477 | −4,573 | −0,190 | −20,590 | −3,655 |
| WDO | soma_ret_5 | 1 | −4,486 | −5,250 | −0,068 | −50,874 | −2,484 |
| WDO | imbalance | 5 | −3,680 | −3,701 | −0,586 | −13,410 | −9,295 |
| WDO | imbalance_sem_diretos | 5 | −3,572 | −4,143 | −1,141 | −13,830 | −17,031 |
| WIN | imbalance_l2 | 15 | −3,228 | −3,316 | −0,679 | −17,529 | −7,351 |

- **Sem 26/10, o pregão seguinte ao 2º turno da eleição, as 6 ficam mais fortes no treino:** o efeito não vem desse pregão.

![As regras do treino no teste](../figures/ch13_teste.png)

### A8. O custo de meio tick (notebook, seção 8)
- **O meio tick médio no treino** é de 0,457 bps no WDO e 0,141 bps no WIN.

| Conjunto | Regras | Bruto > custo no treino | Líquido com t > 2 no treino | Bruto > custo no teste | Custo ÷ resultado bruto no treino (mediana) |
|---|---|---|---|---|---|
| Todas as 136 regras | 136 | 48 | 2 | 33 | 2,431 |
| BH q = 0,1, por minutos | 21 | 17 | 1 | 9 | 0,201 |
| BH q = 0,1, por pregões | 6 | 1 | 1 | 1 | 3,123 |
| Holm, por pregões | 2 | 0 | 0 | 0 | 2,409 |
| Máximo de t, permutando pregões | 3 | 0 | 0 | 0 | 2,482 |

- **As descobertas por pregões, em bps por pregão (todas na direção contrária):**

| Ativo | Sinal | h | Bruto, treino | Giro (unidades/pregão) | Custo, treino | Líquido, treino | Líquido, teste |
|---|---|---|---|---|---|---|---|
| WDO | ret | 1 | 65,74 | 581,45 | 265,82 | −200,08 | −201,30 |
| WDO | ret | 5 | 20,59 | 111,84 | 51,10 | −30,51 | −44,80 |
| WDO | soma_ret_5 | 1 | 50,87 | 259,64 | 118,83 | −67,96 | −101,07 |
| WDO | imbalance | 5 | 13,41 | 114,24 | 52,23 | −38,82 | −40,09 |
| WDO | imbalance_sem_diretos | 5 | 13,83 | 113,84 | 52,06 | −38,23 | −32,49 |
| WIN | imbalance_l2 | 15 | 17,53 | 38,06 | 5,34 | 12,19 | 1,91 |

- **As regras que pagam o custo no treino são quase todas do WIN e de horizonte longo:** no WDO, 1, 1, 2 e 2 nos horizontes de 1, 5, 15 e 30 minutos; no WIN, 4, 9, 13 e 16. Nenhuma regra tem resultado bruto negativo na direção escolhida no treino.

![Resultado bruto × custo no treino](../figures/ch13_custos.png)

### A9. O maior t e o efeito que se consegue ver (notebook, seção 9)
- **O máximo de |t| entre 136 regras sem efeito** (permutações de pregões) tem quantis de 2,729 (50%), 3,558 (90%), 3,854 (95%) e 4,54 (99%). O maior |t| dos dados é de 4,486.

| Corte | \|t\| | p-valor de cada teste | Número de testes equivalente (0,05 ÷ p) | Sharpe diário para 80% de poder | Efeito na regra de desvio-padrão mediano (bps/pregão) | Regras que passam nos dados |
|---|---|---|---|---|---|---|
| Sem correção (5%) | 2,0796 | 0,0500 | 1,0000 | 0,6264 | 31,9001 | 18 |
| \|t\| > 3 (Harvey, Liu e Zhu) | 3,0000 | 0,0068 | 7,3294 | 0,8294 | 42,2377 | 6 |
| Máximo de t (95%) | 3,8536 | 0,0009 | 54,2591 | 1,0200 | 51,9454 | 3 |
| Bonferroni (m = 136) | 4,2381 | 0,0004 | 136,0000 | 1,1066 | 56,3523 | 2 |

- **O desvio-padrão diário mediano das 136 regras** é de 50,92 bps.

![Poder do teste conforme o corte](../figures/ch13_poder.png)

---

## Apêndice técnico

**Dados.** `src/dataset.py`: `carregar_ampliado()` e `dividir()`, com as features de `GRUPOS`; barras de 1 minuto (`bars_1min`, de `src/pipeline.py`) para os retornos seguintes e o preço médio do pregão, com o log-retorno calculado dentro dos trechos de `src/features.py` (`trading_segments`, que corta o pregão em pausas de mais de 5 minutos); `matriz_dias(barras, largura=60)` de `src/nao_supervisionado.py` para a volatilidade por hora.

**Modelos e métodos.**

| Seção | Método | Implementação |
|---|---|---|
| A1 | Um teste e poder | t dos resultados diários; `scipy.stats.nct` para o poder e `scipy.optimize.brentq` para o Sharpe mínimo |
| A2 | Placebos | `estatisticas_pareadas(C, Q, N, perm)` de `src/testes_multiplos.py`, com as somas dos produtos, dos quadrados e dos minutos em comum entre o pregão do sinal e o dos retornos; 1.000 permutações sem pontos fixos |
| A3 | Bonferroni e Holm | `rejeitar(p, nivel, metodo)` e `p_ajustados(p, metodo)` de `src/testes_multiplos.py`, vetorizados nas linhas (os 1.000 placebos de uma vez) |
| A4 | Tukey e Scheffé | `pairwise_tukeyhsd` do statsmodels; `scipy.stats.studentized_range` para o corte; bootstrap de pregões com `max_t_degraus`; F de Scheffé e de Hotelling do `scipy.stats` |
| A5 | Benjamini-Hochberg | `rejeitar(..., "bh")` e `p_ajustados(..., "bh")`; verdade conhecida nos 1.000 placebos |
| A6 | Reamostragem | permutações de pregões em lotes de 1.000; embaralhamento de minutos em lotes de 500, em paralelo (`joblib`); `max_t_degraus(t, t_nulo)` e `fdr_reamostragem(t, t_nulo, q)` de `src/testes_multiplos.py` |
| A7 | Teste | t dos 10 resultados diários de teste |
| A8 | Custos | giro pela soma das mudanças da posição em parcelas; meio tick em bps do preço médio de fechamento do pregão |
| A9 | Maior t | quantis do máximo de \|t\| nas permutações de pregões; poder pela t não central |

**Bibliotecas.** statsmodels 0.15.0, scipy 1.16.3, joblib 1.6.0, numpy 2.5.5, pandas 2.3.3, matplotlib 3.11.2. Sementes fixas em todos os sorteios. Os processos paralelos rodam com uma linha de execução cada (`OMP_NUM_THREADS=1`).

**Verificações feitas.**
- `tests/test_testes_multiplos.py`: a grade pregões × minutos; as decisões e os p-valores ajustados de Bonferroni, Holm e Benjamini-Hochberg iguais aos do `multipletests` do statsmodels, também linha a linha; o exemplo dos gestores de fundos do livro (o Bonferroni rejeita só o 1º, e o Holm, o 1º e o 3º); o t por pregões e o t por minutos de `estatisticas_pareadas` iguais ao `ttest_1samp` do scipy, na identidade e num pareamento deslocado; o máximo de t em degraus igual à versão em laço, igual ao p de permutação comum quando há um teste só e sem penalizar testes idênticos; o algoritmo 13.4 num exemplo feito à mão.
- O resultado diário de cada regra calculado pelas somas de `estatisticas_pareadas` é igual ao da soma direta nos pregões de treino (conferido dentro do notebook).
- Os placebos por pregões rejeitam perto de 5% em cada horizonte (A2), o que confere a calibração do t por pregões antes de usá-lo nas correções.
- Todas as escolhas (direção das regras, conjuntos de descobertas, contraste) usam só o treino; o teste só entra nas tabelas de resultado.
- O notebook roda em cerca de meio minuto.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

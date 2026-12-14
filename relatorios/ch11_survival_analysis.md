# Cap. 11: Análise de sobrevivência aplicada a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Todas as escolhas usam o treino (20/10 a 19/11, 22 pregões); o teste (23/11 a 04/12, 10 pregões) só confere. **Versão:** 14/12/2026. **Detalhamento e código:** [notebook do cap. 11](../notebooks/ch11_survival_analysis.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#análise-de-sobrevivência-e-dados-censurados-islp-cap-11).

---

## Perguntas respondidas

**1. Quanto tempo o preço leva para andar 10 pontos no WDO ou 500 no WIN, para qualquer lado?**
Cerca de meia hora: no treino, a mediana é de 33 minutos no WDO e 34 no WIN. Depende muito do horário (no WDO, 16 minutos nas entradas entre 9h e 10h e 52 depois das 14h) e do período: no teste, o WDO levou 18 minutos ([A3](#a3-curva-de-kaplan-meier-notebook-seção-3)).

**2. Quanto a censura pesa nestes dados?**
Pouco no total e muito no fim do dia. O fim do trecho de negociação censura 12,03% das entradas do treino no WDO e 15,69% no WIN, quase todas da tarde: no WDO, 0,6% das entradas das 14h às 14h30 e 88,7% das entradas depois das 18h ([A1](#a1-tempo-de-falha-e-tempo-de-censura-notebook-seção-1)).

**3. O que acontece se as entradas censuradas forem descartadas, ou a censura for tratada como toque? E quando a curva de Kaplan-Meier erra?**
As duas saídas subestimam a sobrevivência, e o erro cresce com o tempo. Com a verdade conhecida e censura independente, S(60) é de 0,276 no WDO; descartar dá 0,066, tratar como toque, 0,139, e Kaplan-Meier, 0,274. Kaplan-Meier erra quando a censura diz algo sobre o tempo: com censura informativa, estima 0,330. Com a censura pelo relógio, a dos dados reais, erra nos tempos longos, e separar por horário corrige até 60 minutos ([A2](#a2-por-que-não-descartar-os-censurados-e-a-censura-independente-notebook-seção-2)).

**4. A volatilidade prevista e a tendência recente mudam o tempo até o toque?**
A volatilidade prevista muda muito; a tendência, não. Com a volatilidade prevista (σ̂) acima da mediana do treino, o risco de toque é de 2,29 a 3,16 vezes o do grupo de baixo, no treino e no teste. A tendência dos últimos 30 minutos parece significativa pelo log-rank em 3 dos 4 casos, e o erro-padrão robusto por pregão desfaz todos ([A4](#a4-teste-log-rank-notebook-seção-4)).

**5. No modelo de Cox, quanto cada preditor multiplica o risco de toque? Os riscos são proporcionais?**
A média das amplitudes dos últimos 30 minutos domina, e a soma dos três coeficientes das amplitudes em log (1,951 no WDO e 1,555 no WIN) fica perto de 2, a escala do movimento browniano. Os riscos não são proporcionais: a razão de riscos entre volatilidade alta e baixa cai com o tempo, e o browniano prevê essa queda ([A5](#a5-modelo-de-riscos-proporcionais-de-cox-notebook-seção-5)).

**6. As 48 features dos caps. 8 a 10, com lasso, ordenam as entradas melhor que o HAR? Que validação escolhe a penalidade?**
Não ordenam melhor. No teste, o índice C fica perto de 0,72 no WDO e 0,70 no WIN para todos os modelos com a amplitude, e os lassos ficam no máximo 0,0049 acima do Cox com HAR + horário. A validação com minutos sorteados escolhe menos encolhimento e promete um índice C de 0,7392 e 0,7536, acima do que o teste entrega ([A6](#a6-cox-com-encolhimento-e-avaliação-notebook-seção-6)).

**7. Se o preço fosse um movimento browniano com a volatilidade prevista pelo HAR, o tempo até o toque seria o observado?**
Em boa parte, sim, sem nenhum parâmetro ajustado aos tempos. No treino, a mediana do tempo até o toque escala com σ̂ elevado a −2,175 no WDO e −2,006 no WIN, e o browniano dá −2. No teste, a inclinação fica mais rasa (−1,638 e −1,740): no 1º decil de σ̂, o preço andou bem mais depressa que o previsto ([A7](#a7-o-movimento-browniano-como-modelo-de-sobrevivência-notebook-seção-7)); a pergunta 10 mostra por quê.

**8. Qual previsão dá a melhor probabilidade de o preço andar a distância em até 30 minutos?**
No WDO, o browniano com σ̂: Brier de 0,1667 no teste, contra 0,1726 do Cox. Ele acompanha a mudança de nível da volatilidade do treino para o teste. No WIN, o Cox com o horário: Brier 0,0176 menor que o do browniano. Uma curva só, sem preditores, é a pior nos dois ([A7](#a7-o-movimento-browniano-como-modelo-de-sobrevivência-notebook-seção-7)).

**9. Os métodos do livro servem com minutos encadeados?**
Dão as estimativas certas e exageram a precisão. A banda de Greenwood, o log-rank, o erro-padrão da fórmula no Cox e a validação com minutos sorteados supõem entradas independentes. Com as versões por pregão, a tendência recente deixa de importar, a escala do browniano deixa de ser rejeitada no WIN e a validação escolhe mais encolhimento ([A3](#a3-curva-de-kaplan-meier-notebook-seção-3) a [A6](#a6-cox-com-encolhimento-e-avaliação-notebook-seção-6)).

**10. Os desvios do browniano vêm da previsão da volatilidade ou do caminho do preço?**
Quase sempre da volatilidade. Medida a espera pela variância que o preço acumulou (o relógio de volatilidade), a diferença entre treino e teste do WDO some (mediana de 0,82 nos dois, contra 33 e 18 minutos), e as medianas ficam a no máximo 1,516 erro-padrão do browniano medido em barras. A exceção é a volatilidade prevista baixa no WIN, no treino e no teste: ali, o preço chega à distância acumulando menos variância que um browniano, com um caminho mais direcional, e incluir a incerteza da previsão não corrige. No WDO, os decis baixos não mostram um padrão ([A8](#a8-o-relógio-de-volatilidade-notebook-seção-8)).

**11. Um stop proporcional à volatilidade prevista torna previsível o tempo até ele?**
Sim. Com d = 5,75 σ̂ no WDO e 5,97 σ̂ no WIN (a mesma média, em bps, do stop fixo), a mediana do tempo até o stop fica entre 24 e 36 minutos em todos os decis de σ̂ do treino no WDO e entre 24 e 33 no WIN, contra 8 a 87 e 6 a 89 com o stop fixo, e a curva única do treino prevê a chance de tocar em até 30 minutos quase tão bem quanto os modelos: no WDO, o índice C do Cox cai de 0,7156 para 0,5153 ([A9](#a9-o-stop-proporcional-à-volatilidade-notebook-seção-9)).

---

## Premissas

1. **O evento:** a partir do fechamento de cada minuto, o preço andar 10 pontos no WDO (20 ticks de 0,5 ponto, cerca de 18 bps) ou 500 pontos no WIN (100 ticks de 5 pontos, cerca de 29 bps), para cima ou para baixo. É o tempo até uma posição aberta naquele minuto bater um stop ou um alvo simétricos. O toque é medido pela máxima e pela mínima dos minutos seguintes, e o tempo, em minutos de relógio até o fim do minuto do toque.
2. **A distância foi escolhida só no treino:** stops redondos, em que o tempo mediano até o toque fica perto de meia hora e a censura, abaixo de 20% das entradas.
3. **Censura administrativa:** se o trecho de negociação (o pregão ou o pedaço entre duas pausas) termina antes do toque, a entrada é censurada no fim dele. O último minuto de cada trecho não entra, porque não tem tempo de observação.
4. **As entradas** são os minutos do conjunto de modelagem dos caps. 6 a 10: 12.431 no WDO e 12.315 no WIN no treino; 5.628 e 5.554 no teste. Entradas de minutos vizinhos compartilham quase todo o caminho do preço até o toque e não são independentes.
5. **A volatilidade prevista σ̂** é a previsão do HAR da amplitude (a amplitude do minuto e as médias das amplitudes dos últimos 5 e 30 minutos) para a volatilidade dos próximos 30 minutos, `vol_fwd_30` em bps, ajustado no treino por mínimos quadrados, com piso de 0,1 bp. É ajustado para prever a volatilidade, e não os tempos até o toque.
6. **O livro e a versão por pregões, lado a lado:** banda de Greenwood × bootstrap por pregões (2.000 reamostragens; 500 nas inclinações das seções 7 e 9 e nas medianas de z da seção 8); log-rank e erro-padrão da fórmula × erro-padrão robusto por pregão (estimador sanduíche agrupado); validação com 5 folds de minutos sorteados × 5 blocos de pregões. A versão por pregões é a recomendada.
7. **Cox:** `lifelines`, com a aproximação de Efron para os empates. O Cox principal usa o HAR da amplitude em log e o horário em 7 faixas (a das 9h às 9h30 como referência). O lasso usa as 48 features dos caps. 8 a 10, padronizadas pelo `lifelines`, com λ de 0,001 a 0,3; um fold em que o otimizador não converge deixa o λ sem nota.
8. **Browniano:** o log do preço como movimento browniano sem tendência, com a volatilidade constante e igual a σ̂ durante a espera, e a distância em bps do preço da entrada. A curva de sobrevivência sai da fórmula fechada, sem nenhum parâmetro ajustado aos tempos.
9. **Avaliação no teste:** o índice C de Harrell, com o erro-padrão das diferenças por bootstrap de pregões; e a probabilidade de tocar em até 30 minutos, com o escore de Brier, nas entradas cujo estado em 30 minutos é conhecido (5.364 no WDO e 5.261 no WIN).
10. **Relógio de volatilidade (seção 8):** z = soma dos log-retornos de 1 minuto ao quadrado, da entrada até o fim do minuto do toque (ou do trecho, na censura), ÷ distância², as duas em bps. A referência é o browniano simulado com a mesma medição (toque pela máxima e mínima de cada minuto, por ponte browniana entre 10 pontos por minuto; 10.000 caminhos para cada um de 12 valores de ρ = σ²/d², de 0,003 a 0,5), na média das curvas com o ρ = (σ̂/d)² de cada entrada. A incerteza da previsão usa 50 quantis do erro log(vol_fwd_30) − log(σ̂) no treino.
11. **Stop proporcional (seção 9):** d = k·σ̂, com k = stop médio do stop fixo ÷ σ̂ médio, no treino; em pontos, arredondado ao tick, com no mínimo 1 tick. O Cox com HAR + horário é reajustado no treino com o stop proporcional.

---

## Achados

### A1. Tempo de falha e tempo de censura (notebook, seção 1)
- **A censura pesa pouco no total e muito no fim do dia:** ficam censuradas 12,03% (WDO) e 15,69% (WIN) das entradas do treino e 8,78% e 14,62% das do teste. A fração sobe com o relógio: no WDO, de 0,6% nas entradas das 14h às 14h30 para 22,9% às 16h30 e 88,7% depois das 18h; no WIN, de 4,4% para 32,9% e 85,8%.
- **A distância regula a censura:** de 5 para 20 pontos no WDO, a censura vai de 3,40% para 40,12%; de 250 para 1.000 pontos no WIN, de 4,73% para 42,85%.
- **Dobrar a distância quadruplica o tempo:** a mediana vai de 8 para 33 e 136 minutos no WDO (5, 10 e 20 pontos) e de 9 para 34 e 140 no WIN (250, 500 e 1.000 pontos), a escala do movimento browniano.

![Entradas censuradas conforme o horário](../figures/ch11_censura.png)

### A2. Por que não descartar os censurados e a censura independente (notebook, seção 2)
Nas entradas do treino com pelo menos 120 minutos até o fim do trecho, sabe-se, para todo t ≤ 120, se o preço já tinha tocado. Sobre elas, impõe-se uma censura artificial e compara-se cada estimativa de S(t) com a verdade.

| S(60) | Verdade | Kaplan-Meier | Descartar as censuradas | Censura como toque | Kaplan-Meier por horário |
|---|---|---|---|---|---|
| WDO, censura independente | 0,276 | 0,274 | 0,066 | 0,139 | |
| WDO, censura informativa | 0,276 | 0,330 | 0,075 | 0,133 | |
| WDO, censura pelo relógio | 0,158 | 0,147 | 0,048 | 0,099 | 0,151 |
| WIN, censura independente | 0,259 | 0,259 | 0,067 | 0,130 | |
| WIN, censura informativa | 0,259 | 0,289 | 0,055 | 0,115 | |
| WIN, censura pelo relógio | 0,110 | 0,085 | 0,040 | 0,049 | 0,113 |

- **Descartar ou tratar como toque subestima a sobrevivência,** em todos os mecanismos, como o livro adverte.
- **Com censura independente, Kaplan-Meier acerta;** com censura informativa (as entradas de σ̂ alto, que tocam antes, saem em até 30 minutos), superestima a sobrevivência.
- **Com a censura pelo relógio, Kaplan-Meier erra nos tempos longos** (no WIN, 0,085 contra 0,110 em 60 minutos), porque a censura depende do horário, e o horário muda o tempo até o toque. Separar por faixa de horário corrige até 60 minutos.

### A3. Curva de Kaplan-Meier (notebook, seção 3)
- **No treino, o preço leva cerca de meia hora:** mediana de 33 minutos no WDO e 34 no WIN; S(30) de 0,523 e 0,543.
- **A fórmula de Greenwood subestima a incerteza:** o erro-padrão de S(30) no treino é de 0,005 pela fórmula nos dois ativos, contra 0,049 (WDO) e 0,037 (WIN) pelo bootstrap por pregões.
- **O WDO ficou mais rápido no teste:** mediana de 18 minutos e S(30) de 0,322 (erro-padrão por pregões de 0,042), contra 33 e 0,523 no treino. No WIN, 31 minutos, contra 34.
- **O horário muda o tempo até o toque:** no WDO, mediana de 16 minutos nas entradas entre 9h e 10h, 23 entre 10h e 14h e 52 depois das 14h; no WIN, 28, 22 e 62.

![Curvas de Kaplan-Meier](../figures/ch11_kaplan_meier.png)

### A4. Teste log-rank (notebook, seção 4)

| Grupo | Período | Razão de riscos | p, log-rank | Erro-padrão de β, fórmula | Erro-padrão de β, por pregão | p, por pregão |
|---|---|---|---|---|---|---|
| WDO, σ̂ acima da mediana | treino | 3,1587 | < 0,0001 | 0,0201 | 0,1168 | < 0,0001 |
| WDO, σ̂ acima da mediana | teste | 2,4528 | < 0,0001 | 0,0319 | 0,1459 | < 0,0001 |
| WDO, retorno de 30 min positivo | treino | 1,1365 | < 0,0001 | 0,0193 | 0,0993 | 0,1974 |
| WDO, retorno de 30 min positivo | teste | 0,9706 | 0,2943 | 0,0281 | 0,0991 | 0,7634 |
| WIN, σ̂ acima da mediana | treino | 2,9876 | < 0,0001 | 0,0205 | 0,1083 | < 0,0001 |
| WIN, σ̂ acima da mediana | teste | 2,2943 | < 0,0001 | 0,0299 | 0,0966 | < 0,0001 |
| WIN, retorno de 30 min positivo | treino | 1,0411 | 0,0406 | 0,0197 | 0,0696 | 0,5626 |
| WIN, retorno de 30 min positivo | teste | 1,1390 | < 0,0001 | 0,0291 | 0,1297 | 0,3155 |

- **A volatilidade prevista separa as curvas por qualquer critério.**
- **A tendência recente parece importar pelo log-rank e não importa:** o efeito muda de sinal do treino para o teste no WDO, e o erro-padrão robusto por pregão, de 3 a 6 vezes o da fórmula, leva os quatro p-valores para 0,1974 a 0,7634.
- **O log-rank e o teste de escore do Cox só coincidem sem empates:** com o tempo em minutos inteiros, há muitos toques no mesmo minuto, e o qui-quadrado do escore com a aproximação de Breslow fica de 2% a 4% abaixo do log-rank (3.496,95 contra 3.566,76 no treino do WDO). Falta a ele o termo de empates da variância, (r − q)/(r − 1).

### A5. Modelo de riscos proporcionais de Cox (notebook, seção 5)
- **A média das amplitudes dos últimos 30 minutos domina:** β de 1,610 no WDO e 1,043 no WIN, contra 0,280 e 0,484 da média dos 5 minutos e 0,061 e 0,028 da amplitude do minuto.
- **A soma dos três β fica perto de 2, a escala do browniano:** 1,951 no WDO e 1,555 no WIN. Se o risco de toque é proporcional a σ²/d², como no browniano depois dos primeiros minutos, e σ é proporcional às amplitudes, a soma é 2. Com o erro-padrão robusto por pregão (0,140 e 0,331), a distância para 2 é de 0,35 e 1,35 erro-padrão; com o da fórmula (0,031 e 0,032), o WIN ficaria a 14,10 erros-padrão de 2.
- **O horário acrescenta no WIN:** com as mesmas amplitudes passadas, o risco de toque das 9h30 às 10h é 2,892 vezes o das 9h às 9h30. No WDO, as razões de risco das faixas ficam entre 1,042 e 1,241, com erros-padrão robustos de 0,150 a 0,289 no β.
- **Os riscos não são proporcionais, e o browniano prevê isso:** a distância vertical entre as curvas de log(−log S) dos terços alto e baixo de σ̂ cai de 3,753 em 5 minutos para 1,600 em 80 no WDO (de 3,707 para 1,371 no WIN). O browniano com σ̂ dá de 5,898 para 1,511 no WDO e de 6,070 para 1,529 no WIN. O β do Cox é uma média dessa razão no tempo: serve para ordenar as entradas, mas erra a probabilidade num horizonte fixo (A7).

![log(−log S) por terço de σ̂](../figures/ch11_riscos_proporcionais.png)

### A6. Cox com encolhimento e avaliação (notebook, seção 6)

| Índice C no teste | WDO | WIN |
|---|---|---|
| Só o horário (Cox com as faixas) | 0,6548 | 0,6865 |
| σ̂ ÷ distância (a ordem do browniano) | 0,7224 | 0,6838 |
| Cox, HAR da amplitude | 0,7190 | 0,6843 |
| Cox, HAR + horário (referência) | 0,7156 | 0,6962 |
| Cox com lasso, λ por minutos sorteados | 0,7175 | 0,6984 |
| Cox com lasso, λ por blocos de pregões | 0,7205 | 0,6994 |

- **Tudo empata, menos o modelo só com o horário no WDO** (0,0608 abaixo da referência, erro-padrão de 0,0219). No WIN, só o horário ordena quase como os modelos com a amplitude (0,0097 abaixo, erro-padrão de 0,0187). Os lassos ficam entre 0,0019 e 0,0049 acima da referência, com erros-padrão de 0,0026 a 0,0103. No WDO, a ordem do browniano, sem nenhum ajuste aos tempos, é a melhor (0,0068 acima, erro-padrão de 0,0024); no WIN, o horário ajuda (a referência fica 0,0124 acima da ordem do browniano, erro-padrão de 0,0063).
- **A validação com minutos sorteados escolhe menos encolhimento e promete demais:** λ de 0,003 (WDO) e 0,001 (WIN, o piso da grade), contra 0,1 e 0,003 com blocos de pregões; índice C de validação de 0,7392 e 0,7536, contra 0,6922 e 0,7056 com blocos. Com o λ dos blocos, o lasso do WDO fica com 6 features, quase só medidas de volatilidade e de atividade.
- **No WIN, o lasso usa uma variável de calendário:** os maiores efeitos são de minuto (−1,74 com blocos) e minuto_ny (+1,75). A diferença entre os dois é constante em cada pregão: −90 minutos nos 9 pregões de outubro e −150 nos 13 de novembro, depois do fim do horário de verão dos EUA. O par funciona como uma dummy de período, que não muda a ordem das entradas no teste.
- **Os grupos de risco separam bem no teste:** no WDO, o terço de risco baixo tem S(30) de 0,673 e mediana de 45 minutos; o de risco alto, 0,157 e 10 minutos. No WIN, 0,738 e 59 contra 0,174 e 13. Com os cortes do treino, 55,83% das entradas do WDO no teste caem no terço de risco alto.

![Curvas de Kaplan-Meier do teste por terço do risco previsto](../figures/ch11_risco_previsto.png)

### A7. O movimento browniano como modelo de sobrevivência (notebook, seção 7)
Se o log do preço fosse um movimento browniano sem tendência com volatilidade σ, o tempo até andar d bps para qualquer lado seria $(d/\sigma)^2 \, T_1$, em que $T_1$ é o tempo do browniano padrão para sair de [−1, 1], com mediana de 0,7575 e média de 1,0000.

- **No treino, o browniano acerta a escala:** a inclinação do log da mediana de Kaplan-Meier contra o log de σ̂, nos 10 decis, é de −2,175 no WDO e −2,006 no WIN (erros-padrão de 0,167 e 0,226); o browniano dá −2. No 6º decil do WDO, as medianas são iguais: 28 minutos.
- **No teste, a inclinação fica mais rasa:** −1,638 no WDO e −1,740 no WIN (erros-padrão de 0,103 e 0,196). No 1º decil, a mediana de Kaplan-Meier é de 34 minutos, contra 78 do browniano, no WDO, e de 51 contra 96 no WIN, com poucas entradas (110 e 234). A8 mostra que o erro não vem só da previsão de σ̂.

| Tocar em até 30 minutos, no teste | Tocou (%) | Prevista, média (%) | Brier | Diferença para o browniano | Erro-padrão |
|---|---|---|---|---|---|
| WDO, Kaplan-Meier do treino | 69,05 | 47,68 | 0,2594 | +0,0927 | 0,0167 |
| WDO, Cox, HAR + horário | 69,05 | 63,00 | 0,1726 | +0,0059 | 0,0020 |
| WDO, browniano com σ̂ | 69,05 | 69,43 | 0,1667 | | |
| WIN, Kaplan-Meier do treino | 51,00 | 45,73 | 0,2527 | +0,0398 | 0,0101 |
| WIN, Cox, HAR + horário | 51,00 | 48,95 | 0,1952 | −0,0176 | 0,0045 |
| WIN, browniano com σ̂ | 51,00 | 47,43 | 0,2128 | | |

- **No WDO, o browniano dá a melhor probabilidade:** acompanha a mudança de nível porque σ̂ entra com expoente 2, fixo pelo modelo; o Cox estimou 1,951 no treino e carrega o risco de base do treino.
- **No WIN, o Cox com o horário é melhor,** como na ordenação (A6).

![Mediana do tempo até o toque: browniano × Kaplan-Meier](../figures/ch11_browniano.png)

### A8. O relógio de volatilidade (notebook, seção 8)
Se o preço se move sem saltos e sem tendência previsível, ele é um browniano quando o tempo é medido pela variância acumulada (Dambis, Dubins e Schwarz). Então z, a variância realizada até o toque ÷ d², teria a distribuição de $T_1$ em qualquer horário, decil ou período, por mais que a volatilidade mude durante a espera. A referência é o browniano medido em barras: sua mediana de z fica entre 0,76 e 0,78 até ρ = 0,03 e sobe para 0,99 em ρ = 0,5, quando o minuto inteiro do toque pesa.

| | Mediana (min) | Mediana de z | Erro-padrão | Referência | (z − ref.) ÷ erro-padrão |
|---|---|---|---|---|---|
| WDO, treino | 33 | 0,82 | 0,039 | 0,78 | 1,027 |
| WDO, teste | 18 | 0,82 | 0,041 | 0,80 | 0,484 |
| WIN, treino | 34 | 0,76 | 0,022 | 0,78 | −0,895 |
| WIN, teste | 31 | 0,72 | 0,040 | 0,78 | −1,516 |

- **No relógio de volatilidade, a diferença entre os períodos some,** e as medianas ficam perto da referência.
- **A dependência da volatilidade e do horário quase some:** a inclinação do log da mediana contra o log de σ̂ vai de −2,175 em minutos para −0,150 em z no treino do WDO e de −2,006 para 0,125 no WIN (a referência dá 0,088 e 0,075). No teste, 0,219 no WDO e 0,322 no WIN (erros-padrão de 0,212 e 0,111; referência de 0,095 e 0,078): a do WIN é o desvio dos decis baixos, abaixo. Por horário, as medianas de z do treino ficam entre 0,80 e 0,83 no WDO e entre 0,74 e 0,82 no WIN, contra 16 a 52 e 22 a 62 minutos.
- **A exceção é a volatilidade prevista baixa no WIN:** no 1º decil do treino, a mediana de z é de 0,62 (erro-padrão de 0,031), contra 0,77 da referência; no teste, do 1º ao 4º decil, de 0,49 a 0,69. O preço chegou à distância acumulando menos variância do que um browniano precisaria: o caminho foi mais direcional.
- **No WDO, os decis baixos não mostram um padrão:** o 1º decil do teste fica em 0,52 (erro-padrão de 0,129), abaixo da referência, mas os três primeiros decis do treino ficam acima dela, de 0,89 a 1,03 (erros-padrão de 0,108 a 0,179).
- **A incerteza da previsão não corrige isso:** com σ̂·e^ε, a probabilidade prevista de tocar em até 30 minutos no 1º decil do teste vai de 13,3% para 14,2% no WDO (36,4% tocaram) e de 8,5% para 10,6% no WIN (42,2%). No total, o Brier fica 0,0014 (WDO) e 0,0013 (WIN) acima do browniano simples, com erros-padrão de 0,0017.

![Sobrevivência no relógio de volatilidade](../figures/ch11_relogio.png)

### A9. O stop proporcional à volatilidade (notebook, seção 9)
Com d = k·σ̂, o browniano daria o mesmo tempo até o stop em qualquer horário ou nível de agitação. k = 5,75 (WDO) e 5,97 (WIN) dá a mesma média do stop fixo (18,29 e 28,13 bps), com o stop indo de 10,9 a 26,8 bps no WDO e de 16,4 a 42,2 bps no WIN, entre o 1º e o 9º decil do stop no treino (os 80% centrais das entradas).

| | Mediana entre os decis de σ̂, treino (min) | Inclinação contra log σ̂, treino | Mediana, treino → teste (min) | Censuradas, treino (%) |
|---|---|---|---|---|
| WDO, stop fixo | 8 a 87 | −2,175 | 33 → 18 | 12,034 |
| WDO, stop proporcional | 24 a 36 | −0,356 | 29 → 26 | 7,642 |
| WIN, stop fixo | 6 a 89 | −2,006 | 34 → 31 | 15,688 |
| WIN, stop proporcional | 24 a 33 | −0,169 | 29 → 26 | 8,323 |

- **O tempo até o stop fica quase igual em toda volatilidade, horário e período.** Por horário, 25, 26 e 32 minutos no WDO, contra 16, 23 e 52 com o stop fixo.
- **Quase não sobra o que prever:** no WDO, o browniano e o Cox melhoram o Brier da curva única do treino em só 0,0024 (erros-padrão de 0,0027 e 0,0031), e o índice C do Cox cai de 0,7156 para 0,5153. No WIN, o Cox ainda ganha 0,0096 (erro-padrão de 0,0025), com índice C de 0,5706; o horário acrescenta às amplitudes no WIN (A5). Com o stop fixo, os modelos ganham de 0,0398 a 0,0927.
- **O nível ainda muda um pouco:** no teste, 57,19% (WDO) e 56,87% (WIN) das entradas tocaram o stop proporcional em até 30 minutos, contra 52,33% e 51,45% previstos pela curva do treino. O browniano, que com esse stop dá quase a mesma probabilidade a todas as entradas, previu 58,49% e 54,87%: o preço foi mais lento que o browniano no treino e ficou perto dele no teste, a diferença entre os períodos de A7. É daí que vem o pequeno ganho do browniano sobre a curva do treino.
- **O custo:** o risco por contrato varia com σ̂. Com a posição inversamente proporcional a σ̂ (cap. 10), o risco por operação volta a ser constante.

![Stop fixo × stop proporcional](../figures/ch11_stop_proporcional.png)

---

## Apêndice técnico

**Dados.** `src/dataset.py`: `carregar_ampliado()`, com `CANDIDATAS`, `EXTRAS`, `HAR_AMP` e o grupo de horário de `GRUPOS`; barras de 1 minuto (`bars_1min`) para a máxima e a mínima dos minutos seguintes, dentro dos trechos de `src/features.py` (`trading_segments`, que corta o pregão em pausas de mais de 5 minutos).

**Modelos e métodos.**

| Seção | Método | Implementação |
|---|---|---|
| A1 | Tempo até o toque | `tempo_ate_toque(barras, distancia)` de `src/sobrevivencia.py`: para cada trecho, a matriz de toques (máxima ≥ fechamento + d ou mínima ≤ fechamento − d) nos minutos seguintes e o primeiro deles |
| A2 | Censura artificial | entradas com 120 minutos de observação; censura sorteada entre 0 e 120 minutos, fechamento fictício às 13h e saída em até 30 minutos para o terço de σ̂ mais alto; Kaplan-Meier por faixa combinado pelo peso de cada faixa |
| A3 | Kaplan-Meier | a curva a partir das contagens de cada pregão (confere com `KaplanMeierFitter` até 120 minutos); Greenwood; bootstrap por pregões com 2.000 reamostragens |
| A4 | Log-rank | `logrank_test` do `lifelines`; `logrank_e_escore` de `src/sobrevivencia.py` (log-rank e escore com Breslow); `CoxPHFitter` com o grupo como preditor, com e sem `cluster_col="dia"` |
| A5 | Cox | `CoxPHFitter` (Efron), com e sem `cluster_col="dia"`; erro-padrão da soma dos três β pela reparametrização com log_amp_media_30, log_amp_media_5 − log_amp_media_30 e log_amplitude − log_amp_media_30; log(−log S) de `KaplanMeierFitter` por terço de σ̂ |
| A6 | Lasso e avaliação | `CoxPHFitter(penalizer=λ, l1_ratio=1.0)`, λ de 0,001 a 0,3, pela log-verossimilhança parcial de validação (`score`); `folds_minutos` e `folds_pregoes` de `src/validacao.py`; índice C pela contagem de pares por par de pregões (confere com `concordance_index` do `lifelines`), diferença com bootstrap de pregões |
| A7 | Browniano e calibração | `sobrevivencia_browniano(t, σ, d)` de `src/sobrevivencia.py` (soma de imagens para u = tσ²/d² < 1 e série de Fourier para u ≥ 1); inclinação por mínimos quadrados nos 10 decis, com bootstrap de pregões (500 reamostragens); `predict_survival_function` do Cox em 30 minutos; Brier com bootstrap de pregões |
| A8 | Relógio de volatilidade | `variancia_realizada(barras, tempo)` e `simular_toque_em_barras(rho, n, tmax)` de `src/sobrevivencia.py`; Kaplan-Meier de z pelas contagens por pregão numa grade de 0,01; bootstrap de pregões (500 reamostragens), com o erro-padrão nas reamostragens em que a mediana existe; mistura do browniano em 50 quantis do erro de previsão do HAR; um ρ fora da grade simulada usa a curva da ponta |
| A9 | Stop proporcional | `tempo_ate_toque(barras, distancias)` com uma distância por minuto, k·σ̂ arredondado ao tick; inclinação com bootstrap de pregões (500 reamostragens); `CoxPHFitter` reajustado; Brier no teste, com bootstrap de pregões, e índice C |

**Bibliotecas.** lifelines 0.30.3, scikit-learn 1.9.1, scipy 1.16.3, joblib 1.6.0, numpy 2.5.5, pandas 2.3.3, matplotlib 3.11.2. Sementes fixas em todos os sorteios. A validação do lasso roda em paralelo (`joblib`).

**Verificações feitas.**
- `tests/test_sobrevivencia.py`: o tempo até o toque para cima e para baixo, a censura no fim do trecho, o minuto da entrada fora da conta e o tempo de relógio com pausa; a curva do browniano nos extremos, contínua em u = 1, com a escala d²/σ², a média d²/σ² e uma simulação; o log-rank igual ao do `lifelines`, com e sem empates, e o escore com Breslow menor com empates; a distância por minuto, a variância realizada dentro do trecho (sem o retorno que atravessa a pausa) e a simulação em barras, que reproduz a curva do browniano minuto a minuto e, com muitos minutos até o toque, a mediana 0,7575 de $T_1$.
- A curva de Kaplan-Meier pelas contagens confere com o `lifelines` em todos os minutos até 120, e o índice C pela contagem de pares, com o `concordance_index`.
- Os erros-padrão robustos por pregão do `lifelines` ficam próximos dos do `PHReg` do `statsmodels` com `groups`.
- Todas as escolhas usam só o treino; o teste só entra nas tabelas de resultado.
- Escolhas no limite das grades: o λ de 0,001 escolhido com minutos sorteados no WIN é o piso da grade, e o ótimo desses folds pode estar abaixo dele, o que só reforça A6 (minutos sorteados escolhem menos encolhimento). O λ de 0,1 escolhido com blocos no WDO fica abaixo do topo da grade (0,3). Com λ = 0,3, o otimizador do `lifelines` não converge num dos 5 blocos do WIN, e esse λ fica sem nota. Na referência de A8, as entradas com ρ fora da grade simulada (0,003 a 0,5) usam a curva da ponta; abaixo de ρ = 0,03, a mediana de z da referência já é plana.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

# Cap. 12: Aprendizado não supervisionado aplicado a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Todas as escolhas usam o treino (20/10 a 19/11, 22 pregões); o teste (23/11 a 04/12, 10 pregões) só confere. **Versão:** 14/12/2026. **Detalhamento e código:** [notebook do cap. 12](../notebooks/ch12_unsupervised_learning.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#aprendizado-não-supervisionado-islp-cap-12).

---

## Perguntas respondidas

**1. Que direções resumem as 48 features dos minutos?**
A 1ª componente principal é o nível de agitação: explica 27,5% da variância das features padronizadas no WDO e 26,8% no WIN, com as maiores cargas, todas positivas, nas médias de amplitude e de volatilidade. A 2ª é o movimento com sinal (soma dos retornos e desequilíbrio do fluxo), e a 3ª mistura o horário e o desequilíbrio. As features não se resumem em poucas direções: chegar a 90% da variância exige 23 componentes no WDO e 22 no WIN. No teste, a 1ª componente se mantém (|cos| de 0,989 e 0,968 com a do teste), e a 3ª do WIN vira outra direção (0,227) ([A1](#a1-componentes-principais-das-features-dos-minutos-notebook-seção-1)).

**2. Por que padronizar as features antes da PCA?**
Porque, sem padronizar, a 1ª componente é o relógio. Medidos em minutos, minuto_ny e minuto têm variância de 27533,8 e 26633,6 no WDO, contra uma mediana de 6,7 entre as 48 features, e a 1ª componente fica com 88,1% da variância (78,0% no WIN). Na matriz dos pregões, em que todas as colunas estão na mesma unidade, a PCA é feita sem padronizar ([A2](#a2-a-escala-das-variáveis-notebook-seção-2)).

**3. A curva de agitação do dia tem quantas dimensões?**
Uma clara: o nível do dia. Pela análise paralela, só a 1ª componente dos pregões passa do nulo no WDO (52,6% da variância, contra 21,2% no quantil de 95% dos dados embaralhados). No WIN, a 2ª fica no limite (18,4% contra 18,1%). A 1ª tem todas as cargas positivas e correlação de 0,996 (WDO) e 0,993 (WIN) com a média do dia: um dia agitado é agitado em todas as meias horas ([A3](#a3-a-pca-dos-pregões-e-quantas-componentes-usar-notebook-seção-3)).

**4. Às 12h, a manhã prevê a volatilidade da tarde?**
No WDO, sim; no WIN, não. Com o preenchimento de matrizes de posto 1, o R² da tarde no teste é de 27,69% no WDO contra as médias das colunas, e a regra simples do nível do dia (as médias das colunas mais o desvio médio da manhã) chega a 33,89%. No WIN, os dois pioram (−8,10% e −5,69%). Com 2 ou mais componentes, o algoritmo do livro sobreajusta, e o erro dispara ([A4](#a4-preenchimento-de-matrizes-notebook-seção-4)).

**5. Existem tipos de dia?**
Não nestes 22 pregões. Nenhuma partição do k-means passa de um nulo gaussiano sem grupos (p de 0,505 a 1,000): uma única normal com a mesma covariância produz grupos tão separados quanto os reais. As silhuetas são baixas, e as mais altas vêm de grupos de 1 ou 2 pregões. Isso quer dizer que não há grupos **separados**, e não que os pregões sejam iguais: a própria diferença entre outubro e novembro, tomada como partição, separa os pregões menos que o k-means separa dados gaussianos sem grupos, e o teste não a veria ([A5](#a5-k-means-notebook-seção-5), [A7](#a7-os-grupos-existem-notebook-seção-7) e [A10](#a10-o-ruído-de-medição-da-forma-do-dia-notebook-seção-10)).

**6. O agrupamento resiste às escolhas que o livro diz que importam?**
Não. As partições mudam com a reamostragem de pregões (ARI de 0,336 a 0,680), com a ligação (as ligações simples e média isolam pregões um a um), com a distância e com decisões pequenas (ARI com a referência de −0,070 a 1,000). Os 20 inícios do laboratório do livro param num ótimo local do k-means em 5 de 8 casos. No WIN, procurando entre as variações, o ARI com a divisão outubro × novembro vai de −0,006 a 0,601: sempre aparece um agrupamento que parece separar os períodos ([A5](#a5-k-means-notebook-seção-5) a [A7](#a7-os-grupos-existem-notebook-seção-7)).

**7. Os minutos formam grupos?**
Formam um corte num contínuo de agitação. Com K = 2, o grupo menor é o dos minutos agitados (22,79% dos minutos do WDO), concentrado em 5 pregões, e 26/10 tem 17,19% dele. A direção do corte se repete entre metades de pregões, mas o lugar depende da metade em que está 26/10 ([A8](#a8-grupos-de-minutos-notebook-seção-8)).

**8. A forma do dia segue o relógio de Nova York?**
No WIN, sim. A diferença entre a volatilidade da meia hora da abertura de Nova York e a da meia hora seguinte troca de sinal no relógio de Brasília quando os EUA saem do horário de verão (0,352 em outubro e −0,167 em novembro), e nenhuma de 5.000 permutações alcança essa diferença. No relógio de Nova York, fica estável (0,352, 0,471 e 0,383 no teste). No WDO, o efeito é menor e não muda. A PCA e o agrupamento não isolam essa estrutura, que mexe em 2 das 19 janelas. Medida pela mudança do horário de verão, a abertura de lá acrescenta 35,704% à volatilidade da meia hora do WIN, e a meia hora seguinte, 23,475%; o fechamento de Nova York não aparece. Mesmo assim, o perfil fixo no relógio de Brasília prevê a forma de cada pregão quase tão bem quanto o modelo de dois relógios ([A9](#a9-a-abertura-de-nova-york-e-o-horário-de-verão-dos-eua-notebook-seção-9) e [A11](#a11-os-dois-relógios-na-curva-inteira-notebook-seção-11)).

**9. Os métodos do livro servem com minutos encadeados?**
Dão as estimativas certas e prometem precisão demais. O bootstrap da PCA com minutos sorteados dá um erro-padrão da PVE da 1ª componente de 0,4261 ponto no WDO, contra 3,0517 com pregões inteiros. Na escolha de M, as entradas sorteadas prometem um erro de 0,0812, e o teste entrega 0,1329, perto dos 0,1350 prometidos pelas tardes inteiras. Os grupos de minutos se repetem com ARI de 0,858 entre metades de minutos e de 0,120 entre metades de pregões ([A1](#a1-componentes-principais-das-features-dos-minutos-notebook-seção-1), [A4](#a4-preenchimento-de-matrizes-notebook-seção-4) e [A8](#a8-grupos-de-minutos-notebook-seção-8)).

**10. Quanto da forma de cada meia hora é ruído de medição?**
Mais de um terço, na meia hora mediana: 36,547% no WDO e 39,171% no WIN, em janelas de 30 minutos. Medida duas vezes, com os retornos dos minutos pares e com os dos ímpares, a forma tem confiabilidade mediana de 0,635 e 0,608; o nível do dia, 0,984 e 0,982. Com janelas de 1 hora, a forma sobe para 0,806 e 0,759, e ainda nenhum agrupamento passa do nulo ([A10](#a10-o-ruído-de-medição-da-forma-do-dia-notebook-seção-10)).

**11. A cada hora do pregão, quanto se prevê da volatilidade do resto do dia?**
No WDO, bastante; no WIN, quase nada. A melhor previsão é o "HAR das janelas", que soma às médias das colunas o desvio da última meia hora e o desvio médio do dia até ali, com pesos do treino. Na média das previsões feitas das 10h às 16h, o R² contra as médias das colunas é de 51,31% na próxima meia hora e de 29,85% no resto do dia no WDO (erros-padrão de 13,19 e 13,79 pontos), e de 13,57% e 4,75% no WIN, dentro do erro ([A12](#a12-a-previsão-do-resto-do-dia-a-cada-hora-notebook-seção-12)).

---

## Premissas

1. **Dois tipos de observação:** os minutos do conjunto de modelagem dos capítulos anteriores, com as 48 features dos caps. 8 a 10 padronizadas pela média e pelo desvio-padrão do treino; e os pregões, cada um uma linha da matriz da curva de agitação.
2. **A matriz dos pregões:** 19 colunas, uma por meia hora das 9h às 18h30, com 0,5·log da média dos log-retornos de 1 minuto ao quadrado, em bps (o log da volatilidade realizada por minuto). O retorno da primeira barra de cada trecho de negociação não entra. Uma janela em que o preço não se mexeu em nenhum minuto fica faltante: são 3 entradas, todas na abertura de 26/10 (WDO às 9h e às 9h30, WIN às 9h).
3. **Os pregões em cada etapa:** a PCA dos pregões usa os 21 pregões de treino sem 26/10; o agrupamento usa os 22, com as janelas de 26/10 preenchidas pelo posto 1. A validação do agrupamento confere a partição sem 26/10.
4. **PCA:** pelos autovetores da matriz de covariância, com o sinal de cada componente escolhido para a soma das cargas ficar positiva. Nos minutos, sobre as features padronizadas; nos pregões, sobre as colunas só centradas.
5. **O livro e a versão por blocos, lado a lado:** bootstrap da PCA com minutos sorteados × pregões inteiros (300 reamostras, pela covariância ponderada pelas contagens); escolha de M com 10% das entradas sorteadas (20 sorteios) × a tarde inteira de cada pregão de treino; grupos de minutos em metades de minutos sorteados × de pregões inteiros (10 divisões). A versão por blocos é a recomendada.
6. **Análise paralela:** 1.000 embaralhamentos independentes de cada coluna entre os pregões; a componente conta como estrutura se a PVE passa do quantil de 95% do nulo. O erro-padrão das cargas vem de 500 reamostras de pregões.
7. **Preenchimento:** o algoritmo 12.1 do livro com as colunas centradas, até a queda relativa do erro nas entradas observadas ficar abaixo de 10⁻⁷ do erro inicial. No teste, cada pregão é previsto às 12h com todos os anteriores (treino e teste já vistos); a tarde são as 13 janelas das 12h às 18h30. O erro-padrão das diferenças vem de 2.000 reamostras dos 10 pregões de teste.
8. **K-means nos pregões:** 200 inícios (`k-means++`) em todas as partições de referência. Duas representações: nível e forma (a matriz como está) e só a forma (cada linha centrada e dividida pelo seu desvio-padrão, o que equivale à distância por correlação). A partição de referência é a do k-means, só a forma, K = 3.
9. **Validação do agrupamento:** nulo gaussiano com 200 conjuntos de 22 pregões sorteados de uma normal com a média e a covariância reais, com o mesmo k-means (5 inícios) nos dados reais e nos do nulo; estabilidade com 200 reamostras de pregões; validação externa pelo ARI com a divisão outubro × novembro, com 5.000 permutações dos rótulos.
10. **Grupos de minutos:** k-means nas 40 features que não são o horário (as 48 menos minuto, as 6 faixas de horário e minuto_ny), padronizadas.
11. **Relógio de Nova York:** atraso de 60 minutos em relação a Brasília até 30/10 e de 120 depois de 01/11, quando os EUA saem do horário de verão. O teste de permutação entre outubro e novembro é bicaudal, com 5.000 permutações dos pregões.
12. **Ruído de medição:** cada janela medida com os retornos dos minutos pares e com os dos ímpares, nos 21 pregões de treino sem 26/10; a confiabilidade é a correlação entre as metades levada à medida inteira pela fórmula de Spearman-Brown, 2ρ/(1 + ρ). O teste de grupos com janelas de 1 hora (10 janelas; a última, das 18h às 18h30, tem meia hora) repete o da seção 7 nos 22 pregões de treino, com 26/10 preenchido pelo posto 1 (200 conjuntos gaussianos, 5.000 permutações).
13. **Os dois relógios:** a forma de cada pregão (o log da volatilidade menos a média do dia) como um perfil livre no relógio de Brasília mais quatro eventos de Nova York escolhidos antes de olhar os dados (8h30, 9h30, 10h e 15h30 de lá), por mínimos quadrados, com erros-padrão de 1.000 reamostras de pregões dentro de cada período. Modelos comparados pela validação deixando um pregão de fora (21 pregões de treino) e no teste.
14. **A previsão do resto do dia:** às 10h, 11h, …, 16h, o log da volatilidade de cada meia hora que falta, a partir das médias das colunas dos pregões anteriores. Os pesos do HAR das janelas vêm dos 21 pregões de treino sem 26/10, com as médias das colunas dos outros pregões de treino. O teste segue a ordem dos pregões, com todos os anteriores, e o erro-padrão vem de 2.000 reamostras dos 10 pregões de teste.

---

## Achados

### A1. Componentes principais das features dos minutos (notebook, seção 1)
- **A 1ª componente é o nível de agitação:** 27,5% da variância no WDO e 26,8% no WIN, com as maiores cargas em amp_media_5 (+0,26), amp_media_30 (+0,25) e media_30 (+0,25), todas do mesmo sinal: uma componente de tamanho.
- **A 2ª é o movimento com sinal, e a 3ª mistura o horário e o desequilíbrio:** na 2ª, soma_ret_5 (+0,37 no WDO e +0,33 no WIN) e imbalance_5; na 3ª, minuto_ny e minuto. As cinco primeiras somam 50,7% e 52,6%, e 90% exige 23 e 22 componentes.
- **Minutos sorteados subestimam a incerteza:** o erro-padrão da PVE da 1ª componente vai de 0,4261 ponto (minutos) para 3,0517 (pregões) no WDO e de 0,3965 para 3,1177 no WIN. O erro-padrão mediano das cargas vai de 0,0040 para 0,0166 no WDO e de 0,0048 para 0,0212 no WIN.
- **No teste, a 1ª componente se mantém:** as cargas do treino explicam 28,604% (WDO) e 21,894% (WIN) da variância do teste. O |cos| entre as componentes do treino e as do teste é de 0,989 e 0,968 na 1ª, 0,919 e 0,707 na 2ª e 0,720 e 0,227 na 3ª.

![PCA das features dos minutos](../figures/ch12_pca_minutos.png)

### A2. A escala das variáveis (notebook, seção 2)
- **Sem padronizar, a 1ª componente é o relógio:** 88,1% da variância no WDO e 78,0% no WIN, com cargas de +0,71 em minuto_ny e +0,70 em minuto.
- **A unidade decide:** a variância de minuto_ny é de 27533,8 no WDO e 27022,5 no WIN, contra uma variância mediana de 6,7 e 7,1 entre as 48 features. É o caso dos assaltos no exemplo do livro.
- **Na matriz dos pregões,** todas as colunas estão na mesma unidade, e uma janela mais variável de um dia para o outro deve pesar mais: ali, a PCA é feita sem padronizar.

### A3. A PCA dos pregões e quantas componentes usar (notebook, seção 3)

| Ativo | Componente | PVE (%) | Nulo, quantil de 95% (%) | Acima do nulo |
|---|---|---|---|---|
| WDO | PC1 | 52,6 | 21,2 | sim |
| WDO | PC2 | 12,3 | 16,5 | não |
| WDO | PC3 | 10,2 | 13,8 | não |
| WIN | PC1 | 42,1 | 24,6 | sim |
| WIN | PC2 | 18,4 | 18,1 | sim, no limite |
| WIN | PC3 | 11,5 | 14,2 | não |

- **A 1ª componente é o nível do dia:** cargas todas positivas, de 0,133 a 0,325 no WDO e de 0,077 a 0,394 no WIN, e correlação do escore com a média do dia de 0,996 e 0,993. O erro-padrão mediano das cargas é de 0,058 e 0,072.
- **O nível muda com o período:** o escore médio da 1ª componente no WDO é de 0,224 em outubro, −0,138 em novembro e 1,190 no teste; no WIN, 0,731, −0,450 e 0,413.
- **No teste,** a aproximação de posto 1 reconstrói 54,902% da variação dos pregões no WDO e 28,758% no WIN; a de posto 3, 68,177% e 50,677%.

![PCA dos pregões](../figures/ch12_pca_dias.png)

### A4. Preenchimento de matrizes (notebook, seção 4)

| Ativo | Validação | M = 0 | M = 1 | M = 2 | M = 3 |
|---|---|---|---|---|---|
| WDO | entradas sorteadas (o livro) | 0,1538 | 0,0812 | 0,0990 | 0,1308 |
| WDO | tardes de pregões inteiros | 0,1820 | 0,1350 | 1,2512 | 1,2524 |
| WIN | entradas sorteadas (o livro) | 0,1693 | 0,0957 | 0,5487 | 0,6247 |
| WIN | tardes de pregões inteiros | 0,1990 | 0,1751 | 0,5276 | 1,8062 |

- **As duas validações escolhem M = 1, mas as entradas sorteadas prometem perto da metade do erro:** uma entrada sorteada tem as meias horas vizinhas do mesmo pregão à vista; às 12h, a tarde inteira falta. No teste, com M = 1, o erro é de 0,1329 no WDO e de 0,1500 no WIN.
- **A tarde a partir da manhã, no teste** (erro quadrático médio no log da volatilidade de cada meia hora):

| Ativo | Previsão | Erro | R² contra as médias das colunas (%) | Diferença | Erro-padrão |
|---|---|---|---|---|---|
| WDO | médias das colunas (M = 0) | 0,1837 | 0 | | |
| WDO | nível do dia | 0,1215 | 33,89 | −0,0623 | 0,0297 |
| WDO | posto 1 (M = 1) | 0,1329 | 27,69 | −0,0509 | 0,0308 |
| WDO | posto 2 (M = 2) | 0,3724 | −102,69 | 0,1887 | 0,1112 |
| WIN | médias das colunas (M = 0) | 0,1388 | 0 | | |
| WIN | nível do dia | 0,1467 | −5,69 | 0,0079 | 0,0102 |
| WIN | posto 1 (M = 1) | 0,1500 | −8,10 | 0,0112 | 0,0118 |
| WIN | posto 2 (M = 2) | 1,1794 | −749,93 | 1,0406 | 0,6310 |

- **O que o posto 1 leva da manhã para a tarde é o nível do dia,** e a regra simples faz o mesmo. Com M ≥ 2, os escores das componentes saem de só 6 entradas da manhã, e o algoritmo, que impõe o posto sem encolher as componentes, sobreajusta.
- **26/10:** o posto 1 preenche a janela das 9h do WDO com 9,178 bps (a média da coluna é de 5,077), a das 9h30 com 6,418 (3,645) e a das 9h do WIN com 12,698 (6,902). Nas janelas observadas, 26/10 ficou 0,982 (WDO) e 1,149 (WIN) acima da média, em log. As janelas faltam porque o mercado não formou preço na abertura depois da eleição, e não ao acaso: o valor preenchido serve só para manter 26/10 no agrupamento.

![Preenchimento de matrizes](../figures/ch12_preenchimento.png)

### A5. K-means (notebook, seção 5)
- **Silhuetas baixas, e as mais altas com grupos minúsculos:** 0,481 no WIN (nível e forma, K = 2), com um grupo de 2 pregões; 0,354 no WDO (K = 2), com o menor grupo de 6. Na representação só a forma, 0,258 no WDO e 0,420 no WIN, este com um pregão sozinho.
- **20 inícios não bastam:** com K = 3 e 4, os 20 inícios do laboratório do livro param acima do ótimo de 200 inícios em 5 dos 8 casos (125,867 contra 124,418 no WDO, só a forma, K = 3; 96,281 contra 92,019 no WIN, só a forma, K = 4). Uma rodada de um único início chega ao melhor em 0,0% a 4,5% das vezes.
- **A partição de referência** (só a forma, K = 3): no WDO, grupos de 14, 5 e 3 pregões, cada um com 3 de outubro, e o de 3 (21/10, 28/10 e 29/10) todo de outubro; no WIN, 13, 8 e 1, com 23/10 sozinho. Os pregões de teste se espalham: 8, 2 e 0 no WDO e 6, 3 e 1 no WIN. O ARI com o período é de 0,237 e 0,029.

### A6. Agrupamento hierárquico (notebook, seção 6)
- **As ligações simples e média fazem correntes:** cortadas em 3 grupos, 7 das 8 árvores com essas ligações dão 20 + 1 + 1.
- **A ligação completa dá grupos mais equilibrados, diferentes para cada distância:** na correlação, 11 + 8 + 3 no WDO (ARI de 0,574 com o k-means; em 2 grupos, igual ao k-means) e 13 + 8 + 1 no WIN (ARI de 0,041 com o k-means e de 0,601 com o período); na euclidiana, 14 + 6 + 2 e 17 + 4 + 1.
- **Os dendrogramas não mostram ramos longos separando blocos,** e os pregões que se fundem por último são os atípicos (26/10, 19/11, 23/10). No mapa de calor, nas linhas, não aparecem blocos de pregões com a mesma forma.

![Dendrogramas dos pregões](../figures/ch12_dendrogramas.png)

![Mapa de calor com agrupamento](../figures/ch12_mapa_calor.png)

### A7. Os grupos existem? (notebook, seção 7)

| Ativo | Representação | K | Dentro ÷ total | Nulo gaussiano, mediana | p, nulo | ARI médio, bootstrap | ARI com o período | p, permutação |
|---|---|---|---|---|---|---|---|---|
| WDO | nível e forma | 2 | 0,580 | 0,558 | 0,615 | 0,560 | 0,266 | 0,023 |
| WDO | nível e forma | 3 | 0,427 | 0,426 | 0,505 | 0,680 | −0,015 | 0,603 |
| WDO | só a forma | 2 | 0,798 | 0,768 | 0,890 | 0,424 | 0,174 | 0,049 |
| WDO | só a forma | 3 | 0,676 | 0,638 | 0,915 | 0,336 | 0,237 | 0,020 |
| WIN | nível e forma | 2 | 0,631 | 0,576 | 0,815 | 0,438 | 0,099 | 0,152 |
| WIN | nível e forma | 3 | 0,456 | 0,441 | 0,550 | 0,510 | 0,081 | 0,138 |
| WIN | só a forma | 2 | 0,836 | 0,766 | 1,000 | 0,369 | 0,040 | 0,406 |
| WIN | só a forma | 3 | 0,680 | 0,632 | 0,880 | 0,347 | 0,029 | 0,293 |

- **Nenhuma partição passa do nulo gaussiano:** a razão entre a variação dentro dos grupos e a total fica na mediana do nulo ou acima dela. O k-means corta um contínuo.
- **No WDO, três partições se associam ao período** (p de 0,023, 0,049 e 0,020); no WIN, nenhuma. Com o nulo, a leitura é de um deslocamento entre outubro e novembro, e não de tipos separados.
- **Decisões pequenas mudam a partição:** o ARI com a referência vai de −0,070 (só a manhã) a 1,000 (sem 26/10) no WDO e de −0,028 (só a manhã) a 0,579 (K = 4) no WIN. No WIN, o ARI com o período vai de −0,006 (janelas de 15 minutos) a 0,601 (hierárquico, correlação, completa); os mais altos vêm de só a manhã (0,539) e sem 26/10 (0,447). Quem escolhesse a variação depois de ver o resultado anunciaria grupos de outubro e de novembro.

### A8. Grupos de minutos (notebook, seção 8)

| Ativo | K | ARI, metades de minutos | ARI, metades de pregões | ARI, treino → teste |
|---|---|---|---|---|
| WDO | 2 | 0,858 | 0,120 | 0,676 |
| WDO | 3 | 0,854 | 0,361 | 0,446 |
| WIN | 2 | 0,787 | 0,057 | 0,564 |
| WIN | 3 | 0,918 | 0,404 | 0,576 |

- **Com minutos sorteados, a repetição vem de graça:** cada pregão tem minutos nas duas metades.
- **O grupo menor (K = 2) é o dos minutos agitados:** 22,79% dos minutos do WDO, com amp_media_30 média de 8,65 bps, contra 4,24; 5 pregões têm metade deles, e 26/10, 17,19%. No WIN, 19,86%, 15,03 contra 6,44 bps, 5 pregões e 19,79% de 26/10.
- **A direção do corte se repete, e o lugar depende de 26/10:** o |cos| entre as direções do corte nas metades de pregões fica entre 0,905 e 0,911 no WDO e entre 0,796 e 0,801 no WIN. Com 26/10 na metade A, os centroides de A põem 7,613% dos minutos de B no grupo agitado, contra 36,340% pela partição de B (WIN: 2,368% e 37,287%); com 26/10 em B, 42,836% contra 18,131% no WDO e 44,766% contra 10,440% no WIN.

### A9. A abertura de Nova York e o horário de verão dos EUA (notebook, seção 9)

| | WDO, Brasília (10h30 − 11h30) | WDO, Nova York (9h30 − 10h30) | WIN, Brasília (10h30 − 11h30) | WIN, Nova York (9h30 − 10h30) |
|---|---|---|---|---|
| Outubro | 0,107 | 0,107 | 0,352 | 0,352 |
| Novembro | −0,036 | 0,210 | −0,167 | 0,471 |
| Teste | 0,117 | 0,201 | 0,052 | 0,383 |
| Outubro − novembro | 0,143 | −0,104 | 0,519 | −0,119 |
| p, permutação | 0,235 | 0,350 | nenhuma de 5.000 | 0,221 |
| Pregões de novembro com contraste > 0 | 5 de 13 | 10 de 13 | 2 de 13 | 12 de 13 |

- **No WIN, a agitação depois das 10h segue o relógio de Nova York,** e o efeito se mantém no teste. No WDO, o efeito é menor e não muda com o período.
- **A PCA e os grupos não isolam essa estrutura:** o contraste se espalha por várias componentes (no WIN, correlação de 0,513 com a 1ª, 0,376 com a 2ª e −0,478 com a 3ª), as duas janelas têm só 9,972% (WDO) e 6,256% (WIN) da variância total da matriz, e a partição de referência do WIN tem ARI de 0,029 com o período. Um contraste montado com o conhecimento do mercado acha o efeito.

![A forma do dia nos relógios de Brasília e de Nova York](../figures/ch12_nova_york.png)

### A10. O ruído de medição da forma do dia (notebook, seção 10)

| Ativo | Janela (minutos) | Nível do dia: confiabilidade | Forma: confiabilidade mediana | Forma: menor | Forma: maior | Forma: ruído (%) |
|---|---|---|---|---|---|---|
| WDO | 30 | 0,984 | 0,635 | 0,061 | 0,859 | 36,547 |
| WDO | 60 | 0,976 | 0,806 | 0,648 | 0,884 | 19,436 |
| WIN | 30 | 0,982 | 0,608 | −0,187 | 0,882 | 39,171 |
| WIN | 60 | 0,974 | 0,759 | 0,044 | 0,881 | 24,058 |

- **O nível é a média de 19 janelas, e os erros se cancelam; cada janela, sozinha, não.** Por isso a única estrutura clara dos pregões é o nível (A3).
- **Com janelas de 1 hora, os grupos continuam sem passar do nulo** (p de 0,390 a 1,000), mas, no WIN, o k-means com nível e forma separa outubro de novembro com ARI de 0,508 (K = 2) e 0,464 (K = 3), e nenhuma das 5.000 permutações chega lá. A janela de 1 hora foi escolhida antes de ver o resultado, para reduzir o ruído, e não procurada entre as variações de A7; mesmo assim, a partição não passa do nulo, e o corte coincide só em parte com o período.
- **O teste de grupos não vê uma diferença do tamanho da de outubro × novembro:** como partição, a divisão por período tem razão entre a variação dentro dos grupos e a total de 0,917 (WDO) e 0,769 (WIN), com nível e forma em janelas de 30 minutos, contra uma mediana de 0,558 e 0,576 do k-means em dados gaussianos sem grupos. Em todos os 200 conjuntos do nulo, nas duas representações e nas duas larguras, o k-means separa mais que a divisão por período.

![Confiabilidade da forma em cada meia hora](../figures/ch12_ruido.png)

### A11. Os dois relógios na curva inteira (notebook, seção 11)

| Ativo | Evento de Nova York | Meia hora de Brasília (outubro → novembro) | Coeficiente (log) | Erro-padrão | Efeito na volatilidade (%) |
|---|---|---|---|---|---|
| WDO | dados dos EUA (8h30) | 09:30 → 10:30 | 0,131 | 0,077 | 14,019 |
| WDO | abertura (9h30) | 10:30 → 11:30 | 0,111 | 0,073 | 11,708 |
| WDO | 10h (dados e 2ª meia hora) | 11:00 → 12:00 | 0,091 | 0,066 | 9,517 |
| WDO | última meia hora (15h30) | 16:30 → 17:30 | 0,030 | 0,081 | 3,021 |
| WIN | dados dos EUA (8h30) | 09:30 → 10:30 | 0,080 | 0,042 | 8,358 |
| WIN | abertura (9h30) | 10:30 → 11:30 | 0,305 | 0,042 | 35,704 |
| WIN | 10h (dados e 2ª meia hora) | 11:00 → 12:00 | 0,211 | 0,049 | 23,475 |
| WIN | última meia hora (15h30) | 16:30 → 17:30 | −0,012 | 0,142 | −1,164 |

- **Os eventos são identificados pela mudança de horário:** com um perfil livre em cada relógio, uma queda suave ao longo do dia poderia ser atribuída a qualquer um dos dois. Só um evento pontual que muda de lugar separa os relógios.
- **Para prever a forma de cada pregão, o relógio de Brasília basta:** na validação deixando um pregão de fora, o modelo de dois relógios erra 0,0016 a menos que o de Brasília no WIN (erro-padrão de 0,0011) e 0,0005 a mais no WDO (0,0008), contra erros de 0,0789 e 0,0674; no teste, erra 0,0013 a mais no WIN (0,0011). Só Nova York e um perfil por período também ficam a menos de dois erros-padrão do modelo de Brasília.
- **O que sobra fica no fim da tarde:** as tardes de outubro do WIN, depois das 15h, ficam acima do modelo, em relação à média do dia, e o fechamento de Nova York não explica isso.
- **Placebo:** em 26/11, Dia de Ação de Graças nos EUA, com a bolsa de lá fechada, o contraste da abertura de Nova York no WIN foi de 0,174, contra uma média de 0,445 (desvio-padrão de 0,256) nos outros pregões com o relógio de novembro; 4 de 22 ficaram abaixo dele. Vai na direção esperada, com um pregão só.

![A forma média do dia e o modelo de dois relógios](../figures/ch12_dois_relogios.png)

### A12. A previsão do resto do dia a cada hora (notebook, seção 12)

R² no teste contra as médias das colunas (%), na média das previsões das 10h às 16h, com o erro-padrão em pontos:

| Ativo | Alvo | HAR das janelas | Nível do dia | Posto 1 | Última meia hora |
|---|---|---|---|---|---|
| WDO | próxima meia hora | 51,31 (13,19) | 47,94 (13,45) | 42,00 (13,56) | 32,42 (21,19) |
| WDO | resto do dia | 29,85 (13,79) | 25,98 (14,26) | 17,89 (13,55) | 0,89 (18,42) |
| WIN | próxima meia hora | 13,57 (11,55) | 2,16 (11,68) | 2,00 (10,80) | −7,98 (18,71) |
| WIN | resto do dia | 4,75 (5,23) | −2,44 (7,14) | −4,21 (8,82) | −10,19 (10,98) |

- **A memória curta serve para a próxima meia hora; para o resto do dia, pesa o nível:** os pesos do HAR das janelas, no WDO, são de 0,418 para a última meia hora e 0,386 para o desvio médio do dia na próxima meia hora, e de 0,152 e 0,580 nas seguintes.
- **No WDO, o nível do dia já se conhece às 10h:** o R² do resto do dia com o HAR das janelas é de 44,79% às 10h e cai até 19,00% às 16h. No WIN, a primeira hora engana: às 10h, o nível do dia dá R² de −44,61% no resto do dia.
- **Às 12h, os números conferem com A4:** o nível do dia e o posto 1 dão 33,89% e 27,69% no resto do dia do WDO.

![R² da previsão do resto do dia, por hora](../figures/ch12_resto_do_dia.png)

---

## Apêndice técnico

**Dados.** `src/dataset.py`: `carregar_ampliado()` e `dividir()`, com `CANDIDATAS`, `EXTRAS` e o grupo de horário de `GRUPOS`; barras de 1 minuto (`bars_1min`, de `src/pipeline.py`) para a matriz dos pregões, dentro dos trechos de `src/features.py` (`trading_segments`, que corta o pregão em pausas de mais de 5 minutos).

**Modelos e métodos.**

| Seção | Método | Implementação |
|---|---|---|
| A1 | PCA e bootstrap | autovetores de `np.cov` por `np.linalg.eigh`; bootstrap pela covariância ponderada pelas contagens de cada minuto (multinomial) ou de cada pregão; \|cos\| entre vetores de cargas |
| A2 | PCA sem padronizar | a mesma PCA nas features em suas unidades |
| A3 | Análise paralela | `matriz_dias(barras)` de `src/nao_supervisionado.py`; autovalores de 1.000 matrizes com cada coluna embaralhada; bootstrap de pregões das cargas; R² da reconstrução de posto M no teste |
| A4 | Preenchimento | `preencher_matriz(X, M)` de `src/nao_supervisionado.py` (algoritmo 12.1, com `np.linalg.svd`); validação por entradas sorteadas e por tardes, em paralelo (`joblib`) |
| A5 | K-means | `KMeans(K, n_init=200, random_state=0)`; `silhouette_score`; `adjusted_rand_score`; 200 rodadas com `n_init=1, init="random"` |
| A6 | Hierárquico | `linkage` com `pdist` (euclidiana e correlação), `fcluster(..., "maxclust")` e `dendrogram` do `scipy`; mapa de calor com `imshow` e os dois dendrogramas da correlação com ligação média |
| A7 | Validação | normal multivariada com `method="eigh"`; `KMeans(n_init=5)` nos dados reais e no nulo; bootstrap com classificação pelos centroides; `ari_permutacoes(a, b, perms)` de `src/nao_supervisionado.py` |
| A8 | Grupos de minutos | `KMeans(n_init=4)` nas metades e `n_init=10` do treino para o teste; diferença entre os dois centroides como direção do corte |
| A9 | Relógio de Nova York | `matriz_dias(barras, inicio="09:30", fim="11:00", atraso_min=...)`, com o atraso de cada pregão; permutação dos pregões entre outubro e novembro |
| A10 | Ruído de medição | `matriz_dias(barras, largura=..., paridade=0 ou 1)`; correlação entre as metades e Spearman-Brown; o nulo gaussiano da seção 7 com janelas de 1 hora; a razão dentro ÷ total da partição por período contra o nulo do k-means com K = 2 |
| A11 | Dois relógios | mínimos quadrados (`np.linalg.lstsq`) com as dummies das janelas e dos eventos centradas em cada pregão; bootstrap estratificado por período; validação deixando um pregão de fora |
| A12 | Resto do dia | médias das colunas com `np.nanmean`; pesos do HAR das janelas por mínimos quadrados sem intercepto, com as médias das colunas sem o próprio pregão; `preencher_matriz(X, 1)`, em paralelo (`joblib`) |

**Bibliotecas.** scikit-learn 1.9.1, scipy 1.16.3, joblib 1.6.0, numpy 2.5.5, pandas 2.3.3, matplotlib 3.11.2. Sementes fixas em todos os sorteios. Os processos paralelos rodam com uma linha de execução cada (`OMP_NUM_THREADS=1`).

**Verificações feitas.**
- `tests/test_nao_supervisionado.py`: o log da volatilidade por janela; o retorno que atravessa a pausa fora da conta; a janela sem formação de preço vazia; o relógio trocado por pregão; o preenchimento que recupera uma matriz de posto baixo e, com M = 0, devolve as médias das colunas; as metades de minutos pares e ímpares; o ARI contra permutações igual ao `adjusted_rand_score` do scikit-learn.
- A PCA pelos autovetores dá a mesma PVE e as mesmas direções que o `PCA` do scikit-learn, nos minutos e nos pregões.
- Às 12h, a previsão do resto do dia (A12) reproduz os números da tarde de A4 para o nível do dia e o posto 1.
- Os p-valores de permutação pela versão vetorizada do ARI são iguais aos do laço com o `adjusted_rand_score`. Como o ARI assume poucos valores, os empates entram no p.
- O k-means com 200 inícios chega ao mesmo ótimo que com 1.000 inícios em todos os casos com K de 2 a 4, nas duas representações e nos dois ativos.
- Todas as escolhas usam só o treino; o teste só entra nas tabelas de resultado. O M escolhido (1) fica no interior da grade de 0 a 5.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

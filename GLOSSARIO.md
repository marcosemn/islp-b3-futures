# Glossário

Conceitos de mercado, microestrutura e estatística que aparecem neste estudo. Cada um tem o que é, por que importa aqui e onde aparece no repositório. A lista cresce conforme novos conceitos entram no código.

**Sumário:** [Mercado e contratos](#mercado-e-contratos) · [Microestrutura](#microestrutura) · [Retornos e estatística descritiva](#retornos-e-estatística-descritiva) · [Regressão e inferência](#regressão-e-inferência) · [Aprendizado estatístico (ISLP cap. 2)](#aprendizado-estatístico-islp-cap-2) · [Regressão linear (ISLP cap. 3)](#regressão-linear-islp-cap-3) · [Classificação (ISLP cap. 4)](#classificação-islp-cap-4) · [Reamostragem (ISLP cap. 5)](#reamostragem-islp-cap-5) · [Seleção e regularização (ISLP cap. 6)](#seleção-e-regularização-islp-cap-6) · [Modelos não lineares (ISLP cap. 7)](#modelos-não-lineares-islp-cap-7) · [Métodos baseados em árvores (ISLP cap. 8)](#métodos-baseados-em-árvores-islp-cap-8) · [Máquinas de vetores de suporte (ISLP cap. 9)](#máquinas-de-vetores-de-suporte-islp-cap-9) · [Aprendizado profundo (ISLP cap. 10)](#aprendizado-profundo-islp-cap-10) · [Análise de sobrevivência e dados censurados (ISLP cap. 11)](#análise-de-sobrevivência-e-dados-censurados-islp-cap-11) · [Aprendizado não supervisionado (ISLP cap. 12)](#aprendizado-não-supervisionado-islp-cap-12) · [Testes múltiplos (ISLP cap. 13)](#testes-múltiplos-islp-cap-13) · [Validação de modelos](#validação-de-modelos)

---

## Mercado e contratos

### WDO e WIN (minicontratos futuros; *mini futures*)
Contratos futuros negociados na B3. **WDO** (mini dólar) vale US$ 10 mil. **WIN** (mini Ibovespa) vale R$ 0,20 por ponto do índice. Os dois são os ativos mais negociados da bolsa, com milhões de negócios por dia.
- **Aqui:** são os dois ativos estudados.

### Tick (variação mínima de preço)
O menor passo em que o preço pode mudar: **0,5 ponto no WDO** (R$ 5 por contrato) e **5 pontos no WIN** (R$ 1 por contrato).
- **Por que importa:** um movimento previsto menor que 1 tick dificilmente paga os custos de operar.
- **Aqui:** [README](README.md#cuidados-metodológicos), na parte de custos.

### Vencimento principal (*front month*)
Em cada momento existem vários contratos de WDO e WIN, um para cada mês de vencimento (ex.: `WINZ26` vence em dezembro de 2026). O vencimento principal é o mais negociado do dia, e é ele que representa o "preço do mercado".
- **Aqui:** `front_month()` em [src/features.py](src/features.py) fica só com ele.

### Rolagem (*roll*, *rollover*)
Quando um contrato se aproxima do vencimento, o mercado migra para o seguinte. Os preços dos dois são um pouco diferentes, então a troca cria um pequeno salto artificial na série. No dólar futuro, a diferença tem causa conhecida: pela **paridade coberta de juros**, o preço futuro é aproximadamente o dólar à vista × (1 + juro em reais) / (1 + juro em dólar) até o vencimento. Como o juro em reais é maior, o vencimento seguinte embute mais um mês desse diferencial e fica acima do anterior.
- **Aqui:** o WDO rolou de `WDOX26` para `WDOZ26` em 30/10/2026 e de `WDOZ26` para `WDOF27` em 30/11/2026. Na segunda rolagem, o vencimento de janeiro negociava 33 pontos (27/11) e 44 pontos (30/11) acima do de dezembro, na mediana dos minutos com negócios nos dois, ou ~0,6% a 0,8% ([notebook 00](notebooks/00_exploracao_wdo_win.ipynb)). Por isso, a comparação entre o fechamento de 27/11 e a abertura de 30/11 tem um salto artificial; os retornos de 1 minuto, calculados dentro do pregão, não.

### Leilão de abertura e de fechamento (*opening* e *closing auction*)
Períodos em que as ordens se acumulam sem negociar e depois são executadas todas a um único preço. A abertura pode ser estendida quando o preço se move demais.
- **Aqui:** explica a pausa na abertura de 26/10 e a barra do WIN às 18:31. A negociação contínua do WIN termina às 18:24:59 (em 28/10, às 18:25:00, e em 25/11, às 18:24:58). Às 18:31, o leilão de fechamento executa de uma vez, num preço único e em no máximo 6 ms, de 800 a 3.100 negócios (8 a 31 mil contratos). `trading_segments()` em [src/features.py](src/features.py) evita que esses saltos virem "retornos de 1 minuto".
- **Limitação para a tick rule:** num leilão não há agressor. Todos os negócios saem no mesmo preço e herdam o sinal do último negócio antes do leilão.

### Gap
Diferença entre o fechamento de um pregão e a abertura do seguinte, causada por notícias que saem com o mercado fechado.
- **Aqui:** em 26/10/2026, o WDO abriu +9,2% e o WIN −14,9% depois do 2º turno da eleição. Os retornos são calculados dentro de cada pregão, para que os gaps não contaminem as estatísticas de 1 minuto.

---

## Microestrutura

### Livro de ofertas (*order book*), bid e ask
O livro reúne as ordens limitadas que esperam execução. O **bid** é a melhor oferta de compra (o maior preço que alguém aceita pagar) e o **ask** é a melhor oferta de venda (o menor preço que alguém aceita receber). O *spread* é a diferença entre os dois.

### Negócio × ordem (*trade* × *order*)
Um **negócio** é uma execução entre uma corretora compradora e uma vendedora. Uma **ordem** grande a mercado consome várias ordens do livro e gera vários negócios no mesmo milissegundo.
- **Aqui:** cerca de 80% dos negócios dividem o milissegundo com outro, e a maior rajada foi de 4.379 negócios do WIN em 1 ms ([notebook 00](notebooks/00_exploracao_wdo_win.ipynb)).

### Tamanho do negócio (*trade size*): contagem × volume
Uma estatística sobre negócios pode ser feita **por contagem** (cada negócio vale 1) ou **ponderada pelo volume** (cada negócio vale o número de contratos). Quando a distribuição do tamanho é muito assimétrica, as duas contam histórias diferentes.
- **Aqui:** 68% dos negócios do WDO são de 1 contrato, mas eles movimentam só 16% do volume. Já os negócios de 11 contratos ou mais são menos de 8% e carregam ~60% dos contratos ([notebook 00](notebooks/00_exploracao_wdo_win.ipynb)).
- **Limitação:** o tamanho do *negócio* não é o tamanho da *ordem*. Uma ordem grande que encontra várias ordens pequenas no livro vira vários negócios pequenos.

### Negócio direto (oferta direta; *cross trade*)
Pela regra da B3 (Manual de Procedimentos Operacionais de Negociação), a oferta direta é "composta por uma oferta de compra e uma oferta de venda [...] registradas simultaneamente por um mesmo preço e pelo mesmo participante, representando o cliente comprador e o cliente vendedor". A B3 só aceita a oferta direta entre a melhor oferta de compra e a de venda (ou nelas, para ordens grandes), rejeita durante leilão e exige um lote mínimo (500 contratos no WDO e no WIN, pelo Ofício Circular 176/2022-PRE; o valor é revisado). Não há agressor.
- **Fonte:** [parecer da CVM sobre ofertas diretas (2021)](https://conteudo.cvm.gov.br/export/sites/cvm/decisoes/anexos/2021/20211123/2389_21.pdf), que reproduz a regra do MPO, e [OC 176/2022-PRE](https://www.b3.com.br/data/files/51/B1/C5/83/E6D05810F534EB48AC094EA8/OC%20176-2022%20PRE%20Regras%20para%20Registro%20de%20Ofertas%20Diretas%20%E2%80%93%20Tamanho%20M%C3%ADnimo%20e%20Thresholds%20de%20Ofertas%20Diretas...%20(PT).pdf).
- **Proxy usada aqui:** o arquivo público não marca os diretos. `direct_trade_proxy()` em [src/features.py](src/features.py) marca os negócios com a mesma corretora dos dois lados, pelo menos 500 contratos e fora dos leilões. A regra diz como um direto tem de ser, mas não garante que todo negócio assim seja direto. Uma corretora que agrediu uma oferta de outro cliente dela também passa no filtro.
- **Aqui:** acima de 5.000 contratos, 98–100% dos negócios têm a mesma corretora dos dois lados, contra 17–39% nos negócios comuns ([notebook 00](notebooks/00_exploracao_wdo_win.ipynb)). Para a tick rule eles são ruído, porque um negócio direto de 30 mil contratos vira uma "agressão" falsa. Por isso as barras têm `imbalance` (todos os negócios) e `imbalance_sem_diretos` (sem a proxy).

### Cauda longa e função de sobrevivência (*heavy tail*, *survival function*, CCDF)
A **função de sobrevivência** P(X ≥ x) dá, para cada valor x, a fração das observações que são pelo menos x. Em escala log-log, uma distribuição de **cauda curta** (como a exponencial) despenca, enquanto uma de **cauda longa** desce quase em linha reta e chega a valores enormes. Uma reta em log-log é a marca de uma *cauda de potência*.
- **Por que importa:** com cauda longa, a média é puxada por poucos valores extremos e descreve mal o caso típico.
- **Aqui:** o tamanho dos negócios. Com a mesma média, uma distribuição de cauda curta tornaria um negócio de 100 contratos praticamente impossível (0,7 em 1 trilhão no WDO). Nos dados, é 1 em cada 406, e 1 em cada ~42 mil negócios do WDO tem pelo menos 1.000 contratos.
- **Como ler o gráfico:** os dois eixos estão em **escala logarítmica** (cada marca vale 10 vezes a anterior), para caberem frações de 1 até 0,00000001. Uma curva quase reta quer dizer que, cada vez que o tamanho é multiplicado por 10, a chance cai por um fator parecido.

### Distribuição geométrica (*geometric distribution*)
A "exponencial" dos números inteiros: cada passo (aqui, cada contrato a mais) multiplica a probabilidade por um fator fixo. É o exemplo clássico de **cauda curta**, porque a probabilidade cai rápido demais para produzir valores enormes.
- **Aqui:** é a linha tracejada de referência no gráfico de P(tamanho ≥ x) do [notebook 00](notebooks/00_exploracao_wdo_win.ipynb), com a mesma média dos dados (fator 0,75 por contrato no WDO).

### Curva de concentração (*concentration curve*)
Ordena os itens do maior para o menor e mostra que fração do total os x% maiores carregam. Se todos fossem iguais, a curva seria a diagonal. Quanto mais longe dela, mais concentrado.
- **Aqui:** os 1% maiores negócios carregam 24% do volume do WDO e 13% do WIN.

### Corretora (participante de negociação; *broker*) e seu código
A instituição que envia as ordens dos clientes à bolsa. No arquivo negócio a negócio, cada negócio traz o **código numérico** da corretora compradora e o da vendedora, mas não o cliente. O código é o do perfil "Participante de Negociação Pleno" na lista oficial de participantes da B3.
- **Limitação:** a mesma corretora dos dois lados quer dizer que ela atendeu quem comprou e quem vendeu, normalmente dois clientes diferentes, e não que alguém negociou consigo mesmo.
- **Aqui:** `src/corretoras.py` traduz os 31 códigos que aparecem em WDO e WIN para nomes curtos (3 = XP, 85 = BTG, 1618 = IDEAL…). O mercado é concentrado: as 5 maiores corretoras fazem 70% do volume do WDO e 84% do WIN ([notebook 00](notebooks/00_exploracao_wdo_win.ipynb)).

### Agressor (*aggressor*)
Quem toma a iniciativa do negócio, enviando uma ordem a mercado contra uma ordem que já estava no livro. Comprar "agredindo" o ask indica pressão compradora; vender no bid indica pressão vendedora.

### Tick rule (regra do tick)
Um jeito de **estimar** o agressor quando os dados não o informam (Lee & Ready, 1991). Se o preço subiu em relação ao negócio anterior, conta como compra agressora; se caiu, como venda; se ficou igual, repete o lado anterior.
- **Por que importa:** o arquivo público da B3 não traz o agressor.
- **Limitação:** é uma aproximação e erra com frequência. Como usa o próprio preço, qualquer relação entre o fluxo estimado e o retorno *do mesmo minuto* é quase automática.
- **Aqui:** `tick_rule()` em [src/features.py](src/features.py). No [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 11), o lado do último negócio de cada minuto, estimado assim, prevê a variação do minuto seguinte no tamanho que o [modelo de Roll](#spread-implícito-de-roll-rolls-implied-spread) diz.

### Desequilíbrio de fluxo (*imbalance*)
(volume de compra agressora − volume de venda agressora) / volume total, num período. Vai de −1 (só vendas) a +1 (só compras).
- **Aqui:** coluna `imbalance` das barras de 1 minuto.

### Bid-ask bounce
Mesmo com o "preço justo" parado, os negócios alternam entre o bid e o ask, e o preço observado oscila. Isso cria uma **autocorrelação negativa artificial** nos retornos de prazo muito curto (Roll, 1984).
- **Aqui:** no [cap. 4](notebooks/ch04_classification.ipynb), entre os minutos do WDO que se moveram, um minuto de alta tende a ser seguido de queda (p-valor 0,0001 no treino), o padrão esperado do *bid-ask bounce*; sem o livro de ofertas, a causa ficava sem confirmação direta. No [notebook 00](notebooks/00_exploracao_wdo_win.ipynb), a mesma reversão, medida no retorno em bps, fica no limite da significância com erros HAC (p-valor 0,017 sem 26/10) e se firma a cada amostra. Ela melhora pouco a classificação no teste (1 ponto, ~1,5 erro-padrão). No [cap. 9](notebooks/ch09_svm.ipynb) (seção 11), é compatível com o que sobra de direção no SVM do WDO, no limite da significância: sozinho, o grupo do retorno com sinal tem AUC de 0,5191 no teste (p-valor de 0,042 com Bonferroni) e mantém 0,5181 entre os minutos com variação; mas a diferença de retorno entre os quintis extremos da pontuação é de 0,034 bps, com erro-padrão de 0,199, contra 0,878 bps de um tick. No [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 8), a reversão de 1 minuto rende 65,74 bps brutos por pregão no treino e paga 265,82 de [custo](#custo-de-transação-e-giro-transaction-cost-turnover) de meio tick: o que ela captura é do tamanho do spread que paga. Na seção 11, os negócios um a um confirmam o mecanismo. O lado do último negócio de cada minuto prevê a variação seguinte em −0,3755 tick no treino e −0,3660 no teste, perto do −s/2 do [spread de Roll](#spread-implícito-de-roll-rolls-implied-spread) (−0,4122). Com o lado, o sinal do minuto deixa de prever (t de −3,7879 para −1,6548). A regra contrária captura 0,124 tick por unidade e paga 0,5 tick a mercado: o *bounce* remunera quem oferece liquidez, e não quem a toma.

### Spread implícito de Roll (*Roll's implied spread*)
Uma estimativa do spread entre o bid e o ask feita só com os preços dos negócios (Roll, 1984). Suponha que o preço justo segue um passeio aleatório e que cada negócio sai no bid ou no ask, com lado independente do anterior. Então o preço observado é o justo mais ou menos s/2, as variações consecutivas têm covariância de $-s^2/4$, e o spread é $s = 2\sqrt{-\text{cov}(\Delta p_t, \Delta p_{t-1})}$.
- **Para que serve:** medir o custo de negociar quando não se tem o livro de ofertas, como nos dados públicos da B3.
- **A previsão no minuto:** pelo mesmo modelo, dado o lado do último negócio (+1 no ask, −1 no bid), a variação seguinte tem média de −s/2 vezes o lado, e nada mais do passado a prevê.
- **Limitações:**
  - se a covariância sair positiva, a estimativa não existe;
  - se negócios seguidos tiverem o mesmo lado (uma ordem grande dividida em vários negócios), a covariância fica menos negativa, e o spread sai abaixo do verdadeiro;
  - uma ordem que agride várias ofertas no mesmo instante deve entrar uma vez só, ou a varredura conta como várias variações.
- **Aqui:** `spread_de_roll()` em [src/features.py](src/features.py). No [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 11), com um preço por instante, o spread de Roll é de 0,824 tick no WDO e de 0,938 no WIN (mediana dos pregões de treino), e 0,985 das variações de preço do WDO são de 1 tick. O lado do último negócio de cada minuto prevê a variação seguinte em −0,3755 tick no WDO, perto dos −0,4122 do modelo.

### Barras de tempo (*time bars*) e OHLC
Agrupar os negócios em intervalos fixos (aqui, 1 minuto) e resumir cada um em **O**pen, **H**igh, **L**ow e **C**lose (abertura, máxima, mínima e fechamento), mais volume e número de negócios.
- **Aqui:** `time_bars()` em [src/features.py](src/features.py).

### VWAP
*Volume-Weighted Average Price*: o preço médio do período ponderado pelo volume de cada negócio.

---

## Retornos e estatística descritiva

### Log-retorno (*log return*)
log(preço atual / preço anterior). Para movimentos pequenos fica quase igual ao retorno percentual. A vantagem é que log-retornos de períodos seguidos podem ser somados.
- **Aqui:** coluna `ret` das barras.

### bps (*basis points*, pontos-base)
1 bp = 0,01%. Unidade prática para retornos pequenos, como os de 1 minuto.

### Curtose e caudas gordas (*kurtosis*, *fat tails*)
A curtose mede o peso das caudas da distribuição, ou seja, a frequência de eventos extremos. A distribuição normal tem curtose 3; acima disso, a distribuição é **leptocúrtica** (caudas gordas).
- **Aqui:** os retornos de 1 minuto têm curtose 11 (WDO) e 19 (WIN). Movimentos extremos são muito mais comuns do que a normal prevê. A curtose depende de poucos minutos: no WDO, uma única queda de 47 bps em 1 minuto (19/11, 12:03) faz boa parte dela. Sorteando pregões no bootstrap, o intervalo de 95% vai de 8,1 a 15,3 (WDO) e de 9,8 a 23,4 (WIN) ([cap. 5](notebooks/ch05_resampling.ipynb), seção 7.4).

### Assimetria (*skewness*)
Mede se a distribuição pende para um lado. Negativa: quedas fortes são mais comuns que altas fortes. Positiva: o contrário.
- **Limitação:** é muito sensível a poucos pontos. Aqui, a assimetria do WIN muda de −0,02 para −0,34 só de tirar 26/10.

### Autocorrelação (*autocorrelation*, ACF)
A correlação de uma série com ela mesma defasada em k períodos ("lag k"): o minuto anterior ajuda a prever o próximo? A banda ±1,96/√n indica até onde o valor ainda é indistinguível de zero.
- **Limitação:** a banda supõe variância constante. Com aglomeração de volatilidade, ela fica estreita demais e exagera a significância.
- **Aqui:** no [notebook 00](notebooks/00_exploracao_wdo_win.ipynb), sem 26/10, o lag 1 do WDO (−0,030) fica fora da banda; com erros HAC, o t cai de −4,1 para −2,4 (p-valor 0,017) e continua significativo a 5%, mas por pouco.

### Aglomeração de volatilidade (*volatility clustering*)
Períodos agitados tendem a vir seguidos de períodos agitados, e calmos de calmos. Aparece como autocorrelação positiva de |retorno|, mesmo quando o retorno em si não tem autocorrelação.
- **Aqui:** a autocorrelação de |ret| no lag 1 é 0,273 (WDO) e 0,314 (WIN) com todos os pregões e ~0,24 sem 26/10. A *intensidade* do movimento é previsível, mas a *direção* não.

### GARCH
Modelo de volatilidade em que a variância de cada período depende do retorno e da variância do período anterior: $\sigma_t^2 = \omega + a\,r_{t-1}^2 + b\,\sigma_{t-1}^2$ (Bollerslev, 1986). Reproduz a aglomeração de volatilidade; $a + b$ mede a persistência (perto de 1, a volatilidade demora a voltar ao normal).
- **Aqui:** o [cap. 5](notebooks/ch05_resampling.ipynb) (seção 7.3) usa um GARCH com persistência de 0,95 para gerar séries com resposta conhecida e testar os métodos de bootstrap.

### Amplitude do minuto (*high-low range*)
A diferença entre a máxima e a mínima do minuto, em bps do fechamento. O \|retorno\| de fechamento a fechamento ignora o que aconteceu dentro do minuto (o preço pode subir e voltar); a amplitude registra essa oscilação e é uma medida de volatilidade mais completa (Parkinson, 1980).
- **Aqui:** no [cap. 6](notebooks/ch06_model_selection.ipynb), é a feature de maior peso no lasso de intensidade nos dois ativos, à frente do \|retorno\| atual, que fica de fora. O poder de previsão está na parte da amplitude acima de 1 tick (t = 8,1 no WDO); a parte de até 1 tick, que um salto entre compra e venda produz, não prevê nada (t = −0,6). Isso afasta a explicação mais simples de microestrutura.

### Volatilidade realizada (*realized volatility*)
Raiz da soma dos retornos ao quadrado num período (aqui, os retornos de 1 minuto de um pregão). Mede quanto o preço oscilou de fato.
- **Aqui:** no [cap. 6](notebooks/ch06_model_selection.ipynb) (seção 11), o alvo `vol_fwd_h` é a raiz da média dos retornos ao quadrado dos próximos h minutos. Ela é bem mais previsível que o \|retorno\| de 1 minuto: com o HAR da amplitude, R² no teste de 62% (WDO) e 39% (WIN) para h = 30, contra 19% e 16% para h = 1.

### Média móvel exponencial (*exponentially weighted moving average*, EWMA)
Média em que o peso de cada observação cai geometricamente com a idade: $v_t = \lambda v_{t-1} + (1-\lambda) x_t$. A **meia-vida** é o tempo para o peso cair pela metade. É a referência clássica para estimar volatilidade recente (RiskMetrics, J.P. Morgan, 1996).
- **Aqui:** no [cap. 4](notebooks/ch04_classification.ipynb), a EWMA do \|retorno\| dentro do pregão, com meia-vida de 20 minutos (WDO) e 10 (WIN), escolhida na validação. Sozinha, ela ordena os minutos extremos melhor que as 9 features (AUC de 0,764 e 0,777, contra 0,742 e 0,758).

### Modelo HAR (*heterogeneous autoregressive*)
Regressão da volatilidade seguinte em médias da volatilidade passada em janelas de tamanhos diferentes (no original, 1 dia, 1 semana e 1 mês; Corsi, 2009). Cada janela representa participantes com horizontes diferentes. É simples e difícil de bater na previsão de volatilidade.
- **HAR da amplitude:** a mesma ideia com a amplitude do minuto no lugar do \|retorno\| (a amplitude atual e as médias dela de 5 e 30 minutos). No [cap. 6](notebooks/ch06_model_selection.ipynb), com 3 features, prevê tanto quanto o lasso com 45 e ganha do HAR em 22 dos 23 pregões de um teste dia a dia, nos dois ativos.
- **Aqui:** na escala de minutos, o \|retorno\| atual e as médias dos últimos 5 e 30 minutos. A regressão só com essas 3 médias tem R² fora da amostra de 17,8% (WDO) e 12,9% (WIN) na intensidade do próximo minuto, contra 14,2% e 9,7% das 9 features do cap. 2.
- **HAR em log (*log-HAR*) e correção de Duan (*smearing*):** a regressão do log da volatilidade nos logs das médias. Um salto isolado pesa menos, e o efeito das médias fica multiplicativo. Para voltar à escala original, a exponencial da previsão dá a média geométrica, e não a média, e fica baixa demais; a **correção de Duan** (1983) multiplica a previsão pela média de exp(resíduo) no ajuste, sem supor normalidade.
- **No [cap. 10](notebooks/ch10_deep_learning.ipynb)** (seção 10.1): na volatilidade dos próximos 30 minutos do WIN, nenhuma extensão linear do HAR com o horário curvo (médias de 60 minutos e do pregão, escala log, volume, retorno com sinal) passa de 47,76% de R² no teste, contra 52,28% da LSTM. A autorregressão com a janela inteira de 60 minutos chega ao R² das redes na validação, mas não no teste (ver [RNN e autorregressão](#rnn-em-séries-temporais-e-autorregressão-autoregression)).
- **HAR das janelas, no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb)** (seção 12): para prever o log da volatilidade das meias horas que faltam no pregão, soma à média da coluna (o valor típico daquela meia hora) o desvio da última meia hora e o desvio médio do dia até ali, com pesos do treino. No WDO, os pesos são de 0,418 e 0,386 na próxima meia hora e de 0,152 e 0,58 nas seguintes: a memória curta pesa na próxima meia hora, e o nível do dia, no resto. Na média das previsões das 10h às 16h, o R² no teste contra as médias das colunas é de 51,31% na próxima meia hora e de 29,85% no resto do dia (WDO), e de 13,57% e 4,75% no WIN, dentro do erro.

### Dimensionamento pela volatilidade (*volatility targeting*)
Ajustar o tamanho da posição pela volatilidade prevista: contratos = risco desejado ÷ volatilidade prevista. Com uma previsão boa, cada posição carrega aproximadamente o mesmo risco, em vez de um risco que sobe e desce com a agitação do mercado. É o uso mais direto de uma previsão de volatilidade quando a direção não é previsível, e a base das estratégias com volatilidade-alvo; Harvey et al. (2018, *The impact of volatility targeting*) mostram que, em ações e crédito, ele reduz a frequência de retornos extremos e a variação da volatilidade da carteira.
- **Como avaliar uma previsão por esse uso:** pela razão ρ = volatilidade realizada ÷ prevista. Quanto menos ρ varia (o desvio-padrão de log ρ), mais estável o risco; o nível médio de ρ no teste, comparado ao do treino, mostra se o risco planejado se manteve quando o mercado mudou; e a frequência de ρ acima do dobro do planejado mede os estouros que importam para stops e limites de perda.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 10.3), dimensionar pelo HAR da amplitude reduz a variação do risco de 42,98% a 47,66% (tamanho fixo) para 27,50% a 33,78%. No WDO, com tamanho fixo, o risco do teste ficou 28,66% acima do planejado e passou do dobro dele em 18,15% dos minutos (15 minutos à frente); com o HAR, 4,85% e 2,38%.

### Stop proporcional à volatilidade (*volatility-scaled stop*; stop pelo ATR)
Fixar o stop (ou o alvo) em múltiplos da volatilidade prevista, d = k·σ̂, em vez de um número fixo de pontos. Na mesa, é comum com o **ATR** (*average true range*): a média, nos últimos n períodos, do maior entre a amplitude do período e as distâncias da máxima e da mínima ao fechamento anterior. Num browniano, o tempo até o stop escala com d²/σ² ([tempo até o toque](#tempo-até-o-toque-e-movimento-browniano-first-passage-time-brownian-motion)); com d proporcional a σ̂, ele tem a mesma distribuição em qualquer regime, se σ̂ for uma boa previsão.
- **O custo:** o stop em pontos varia com a agitação. Para manter o risco por operação constante, o tamanho da posição precisa ser inversamente proporcional a σ̂ (ver [dimensionamento pela volatilidade](#dimensionamento-pela-volatilidade-volatility-targeting)).
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 9), com d = 5,75 σ̂ no WDO e 5,97 σ̂ no WIN (a mesma média do stop fixo), a mediana do tempo até o stop fica entre 24 e 36 minutos em todos os decis de σ̂ do treino do WDO, contra 8 a 87 com o stop fixo (no WIN, 24 a 33, contra 6 a 89). No teste do WDO, a curva única do treino prevê a chance de tocar em até 30 minutos quase tão bem quanto os modelos, e o índice C do Cox cai de 0,7156 para 0,5153.

### Efeito alavancagem (*leverage effect*)
Em ações e índices de ações, a volatilidade sobe mais depois de quedas do que depois de altas do mesmo tamanho. O nome vem da explicação original (Black, 1976): quando o preço cai, a dívida pesa mais no valor da empresa, e a ação fica mais arriscada. Outra explicação é a retroalimentação da volatilidade: mais risco exige retorno esperado maior, o que derruba o preço. Modelos como o GJR-GARCH e o EGARCH incluem esse termo assimétrico. Não confundir com a [alavancagem](#alavancagem-leverage) de uma observação na regressão.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 10.1), somar o retorno com sinal ao HAR melhora a validação na maioria dos casos, mas piora o teste nos dois ativos (de 45,81% para 38,25% de R² no WIN em 30 minutos): o efeito aprendido no treino não se repetiu no teste.

---

## Regressão e inferência

### OLS (mínimos quadrados ordinários; *ordinary least squares*)
A regressão linear comum (cap. 3 do ISLP): encontra a reta que minimiza a soma dos erros ao quadrado. O **beta** diz quanto Y muda, em média, quando X aumenta em 1 unidade.

### Erro-padrão e estatística t (*standard error*, *t-statistic*)
O erro-padrão mede a incerteza da estimativa do beta. A estatística t = beta / erro-padrão diz quantos erros-padrão o beta está longe de zero. Como regra prática, |t| > 2 costuma ser considerado significativo a 5%.

### p-valor (*p-value*)
A probabilidade de observar uma estatística de teste pelo menos tão extrema quanto a observada, **supondo que a hipótese nula H₀ seja verdadeira**. "Extrema" é no sentido da hipótese alternativa: numa alternativa bilateral, |T| ≥ |t| observado. Quanto menor o p-valor, mais difícil explicar o resultado só por acaso. Na regressão, é o caso particular em que a estatística é o t de um coeficiente e H₀ diz que o coeficiente é zero: a chance de ver um beta pelo menos tão longe de zero quanto o estimado se o efeito verdadeiro fosse zero. |t| ≈ 1,96 corresponde a p ≈ 0,05.
- **Sob H₀, o p-valor é uniforme:** se H₀ é verdadeira e a distribuição nula está certa, o p-valor se distribui uniformemente entre 0 e 1, e P(p ≤ α) = α. É por isso que rejeitar quando p ≤ 0,05 dá 5% de [erro tipo I](#poder-de-um-teste-e-erros-tipo-i-e-ii-statistical-power-type-i-e-type-ii-error), e por isso, com m testes de hipóteses nulas verdadeiras, esperam-se m·α p-valores abaixo de α: o ponto de partida do [cap. 13](#testes-múltiplos-islp-cap-13).
- **Limitação:** o p-valor não é a probabilidade de o efeito ser real, e nem diz se o efeito é grande. Com muitos testes, p < 0,05 aparece por acaso (ver testes múltiplos). Ele também herda os problemas do erro-padrão: com erros correlacionados, o p-valor comum sai pequeno demais, e por isso aqui ele vem dos erros HAC.
- **Aqui:** as tabelas de regressão do [notebook 00](notebooks/00_exploracao_wdo_win.ipynb) mostram t e p-valor lado a lado. No [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 2), o histograma dos p-valores de 136 regras de negociação mostra o acúmulo perto de zero em relação ao uniforme: 18 abaixo de 5%, contra 6,8 esperados ao acaso.

### Poder de um teste e erros tipo I e II (*statistical power*, *type I* e *type II error*)
Um teste pode errar de dois jeitos. O **erro tipo I** é rejeitar a hipótese nula quando ela é verdadeira, um falso positivo; a chance dele é o nível de significância, como 5%. O **erro tipo II** é não rejeitar a nula quando ela é falsa, um falso negativo. O **poder** é a chance de rejeitar a nula quando ela é falsa, 1 − P(erro tipo II): a chance de o teste enxergar um efeito que existe. Ele cresce com o tamanho do efeito e com o número de observações e cai com o ruído.
- **Não rejeitar não é confirmar:** um p-valor alto num teste de pouco poder não mostra que o efeito não existe, só que aquele teste não o veria. Para saber, aplica-se o teste a um caso em que há um efeito conhecido, simulado ou real, e vê-se se ele rejeita.
- **Efeito mínimo detectável (*minimum detectable effect*):** o menor efeito que o teste veria com um poder escolhido, em geral 80%. Diz o que uma amostra consegue ver, em vez de quantos dados faltariam. Com efeito de tamanho S (a média dividida pelo desvio-padrão) e n observações independentes, o t segue uma t **não central**, com parâmetro $S\sqrt{n}$, e o poder é a chance de ele passar do corte. Um corte mais alto, como o de uma correção para testes múltiplos, exige um efeito maior.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 10), a divisão outubro × novembro é uma diferença real entre os pregões (o horário de verão dos EUA move a abertura de Nova York), mas, como partição, ela separa menos que o k-means em dados gaussianos sem grupos: a variação dentro dos grupos dividida pela total é de 0,917 no WDO, com nível e forma em meias horas, contra uma mediana de 0,558 no nulo, e fica acima de todos os conjuntos do nulo. O teste de grupos da seção 7 não veria uma diferença desse tamanho; "não há grupos" quer dizer "não há grupos fortes o bastante para esse teste".
- **No [cap. 13](notebooks/ch13_multiple_testing.ipynb)** (seções 1 e 9): com 22 pregões, 80% de poder a 5% exige um [Sharpe diário](#índice-de-sharpe-sharpe-ratio) de 0,63, o que dá 49,42 bps por pregão na reversão de 1 minuto do WDO. Com o corte que controla a FWER entre 136 regras (o [máximo de t](#máximo-de-t-reamostrado-max-t-westfall-young-e-romano-wolf)), o Sharpe exigido sobe para 1,02.

### Número de condição (*condition number*)
A razão entre o maior e o menor valor singular de uma matriz. Mede o quanto erros pequenos, como os de arredondamento, podem ser ampliados ao resolver um sistema linear ou um problema de mínimos quadrados: com número de condição de $10^k$, perdem-se cerca de k dos ~16 dígitos de precisão das contas do computador. Colunas quase colineares, ou em escalas muito diferentes, aumentam o número.
- **Aqui:** no [cap. 7](notebooks/ch07_beyond_linearity.ipynb) (seção 3), a base truncada da spline cúbica no horário tem número de condição de até 1,2 × 10⁹; a B-spline com os mesmos nós, no máximo 40.

### R²
A fração da variação de Y explicada pelo modelo, de 0 a 1 quando medida nos próprios dados do ajuste (com intercepto). Na regressão simples, é a correlação entre X e Y ao quadrado. Em retornos de curto prazo, valores muito pequenos (como 0,1%) já são comuns, e mesmo assim podem ter valor econômico se forem estáveis.

### Significância estatística × tamanho do efeito (*statistical significance* × *effect size*)
O p-valor e a estatística t dizem o quanto se pode ter **certeza** de que um efeito existe (β ≠ 0), não o quanto ele é **forte**. A força está no tamanho do coeficiente e no R². Com muitas observações, o erro-padrão encolhe, e até um efeito irrelevante dá t alto e p-valor minúsculo: dá para ter t = 30 e R² = 0,1%.
- **Exemplo do curso:** entre "R² = 0,9", "p-valor = 0,0001" e "t = 30", só o R² indica uma relação forte.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 11), a AUC de direção do SVM no WDO fica 4,3 erros-padrão acima de 0,5, mas a diferença de retorno entre os quintis extremos da pontuação é de 0,034 bps, com erro-padrão de 0,199, contra 0,878 bps de um tick: significativa na ordenação, e sem efeito visível no retorno médio.

### Erros-padrão HAC (Newey-West; *heteroskedasticity and autocorrelation consistent*)
*Heteroskedasticity and Autocorrelation Consistent.* A fórmula padrão do erro-padrão supõe erros independentes e com variância constante. Em finanças isso falha: a volatilidade muda ao longo do tempo e observações vizinhas se influenciam. O resultado é um erro-padrão pequeno demais, e coisas parecem significativas sem ser. O HAC corrige o erro-padrão para esses dois problemas. O beta não muda, só a incerteza em volta dele.
- **Aqui:** as regressões do [notebook 00](notebooks/00_exploracao_wdo_win.ipynb) usam `cov_type="HAC"`. No teste de reversão de 1 minuto, o HAC reduz o |t| quase pela metade em relação ao erro-padrão comum.
- **Limitação:** com poucas defasagens (aqui, 5 minutos), o HAC só captura a dependência entre observações próximas. Quando o regime dura o dia inteiro, ele também subestima a incerteza: na inclinação do cap. 3, o bootstrap por pregões dá um erro-padrão 2,6 vezes o HAC ([cap. 5](notebooks/ch05_resampling.ipynb), seção 7.2).

### Erro-padrão robusto por agrupamento (*cluster-robust standard error*; estimador sanduíche, *sandwich estimator*)
Um erro-padrão que admite qualquer dependência entre as observações de um mesmo grupo (*cluster*), supondo só que grupos diferentes sejam independentes. A fórmula usual supõe observações independentes; quando elas vêm em grupos correlacionados (minutos do mesmo pregão, alunos da mesma escola), cada observação a mais traz menos informação nova do que a fórmula supõe, e o erro-padrão sai pequeno demais. O estimador **sanduíche** troca o "recheio" da fórmula, a variância suposta do escore (a inclinação da log-verossimilhança), pela variância observada da soma dos escores de cada grupo: $\hat V = A^{-1} B A^{-1}$, com A a curvatura da log-verossimilhança e B a soma, nos grupos, do produto externo do escore somado no grupo.
- **Relação com o HAC:** os [erros-padrão HAC](#erros-padrão-hac-newey-west-heteroskedasticity-and-autocorrelation-consistent) supõem que a dependência cai com a distância no tempo; o agrupamento não supõe formato nenhum dentro do grupo, mas exige independência entre grupos.
- **Limitação:** a estimativa de B usa um termo por grupo. Com poucos grupos (algumas dezenas), ela fica imprecisa e tende a subestimar a variância; com 22 pregões, é uma aproximação.
- **No Python:** no `lifelines`, `CoxPHFitter().fit(df, ..., cluster_col="dia")`; nas regressões do `statsmodels`, `fit(cov_type="cluster", cov_kwds={"groups": ...})`, e no `PHReg`, `fit(groups=...)`.
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 4), o erro-padrão do log da razão de riscos de "retorno dos últimos 30 minutos positivo" é de 0,0993 robusto por pregão, contra 0,0193 pela fórmula (WDO, treino): o efeito, com p-valor do log-rank abaixo de 0,0001, deixa de ser significativo (p = 0,1974).

### Retornos sobrepostos (*overlapping returns*)
Retornos de horizonte maior que o intervalo das observações compartilham minutos: o retorno de 9h00–9h05 e o de 9h01–9h06 têm 4 minutos em comum. Isso cria autocorrelação nos erros da regressão por construção, mesmo sem nenhum sinal.
- **Por que importa:** sem correção, os t ficam inflados. O HAC precisa de `maxlags` pelo menos igual ao horizonte.
- **Aqui:** os testes de 5 e 15 minutos do [notebook 00](notebooks/00_exploracao_wdo_win.ipynb) usam `maxlags` = horizonte + 5. No [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 2), o t que trata os minutos como independentes dá p < 5% em 7,44 de 34 regras sem efeito com horizonte de 30 minutos, contra 1,74 com horizonte de 1 minuto.

### Testes múltiplos e correção de Bonferroni (*multiple testing*, *Bonferroni correction*)
Com um limite de 5%, 1 em cada 20 testes dá "significativo" por puro acaso. Ao testar muitas hipóteses, algum falso positivo é quase certo. Bonferroni divide o nível de significância pelo número de testes: com 18 testes, o |t| exigido sobe de ~2 para ~3. É o tema do [cap. 13](#testes-múltiplos-islp-cap-13) do ISLP.
- **Aqui:** no [notebook 00](notebooks/00_exploracao_wdo_win.ipynb), nenhum dos 18 testes registrados (2 ativos × 3 horizontes × 3 preditores) passa de |t| > 1,96, nem precisaria da correção (|t| > 2,99). Com 18 testes, o acaso sozinho já daria em média 0,9 "significativo". Com 20 pregões, passava o "WDO antecipa o WIN em 1 minuto" (t = −2,7); com 22, ele caiu para −1,7, e passou o fluxo do WIN "prevendo" 5 minutos (t = −2,0); com 27, esse também caiu, para −0,6. Com 32, o maior \|t\| é 1,94, da reversão do WDO, que fica mais forte a cada amostra, como se espera de um efeito real. Falsos positivos mudam de lugar quando a amostra cresce. No [cap. 9](notebooks/ch09_svm.ipynb) (seção 11), com 16 AUCs de direção testadas, o p-valor do SVM do WDO multiplicado por 16 fica em 0,0001, e o do grupo do retorno com sinal, em 0,042, no limite. No [cap. 13](notebooks/ch13_multiple_testing.ipynb), o tema vira o capítulo: 136 regras de negociação, com Bonferroni, Holm, Tukey, Scheffé, Benjamini-Hochberg e reamostragem.

### Antecipação (*lead-lag*)
Quando o movimento de um ativo hoje ajuda a prever o movimento de outro **depois**. É diferente de correlação no mesmo instante, que não serve para prever nada.
- **Aqui:** WDO e WIN têm correlação de −0,47 no mesmo minuto, mas nenhum antecipa o outro em 1 a 15 minutos.

### Correlação × causalidade (*correlation* × *causation*)
Duas variáveis andarem juntas não quer dizer que uma cause a outra. As duas podem estar reagindo a uma terceira coisa, como uma notícia.
- **Aqui:** volume e volatilidade sobem juntos, mas isso não prova que o volume causa a volatilidade.

### Identificação e experimento natural (*identification*, *natural experiment*) e placebo (*placebo test*)
Um efeito é **identificado** quando os dados conseguem, em princípio, separá-lo dos outros: valores diferentes do efeito produzem dados diferentes. Se duas explicações produzem exatamente os mesmos dados, nenhuma quantidade de dados escolhe entre elas, e o ajuste divide o efeito entre as duas por convenção. Um **experimento natural** é uma mudança que ninguém planejou como experimento, mas que move uma causa sem mover as outras, e por isso separa efeitos que costumam andar juntos.
- **Exemplo:** num pregão comum, a abertura de Nova York cai sempre no mesmo horário de Brasília, e não dá para saber se a agitação daquela meia hora vem da abertura de lá ou do horário daqui. A saída dos EUA do horário de verão move a abertura de Nova York uma hora no relógio de Brasília e não muda nada na B3: a agitação que se move junto é a de Nova York.
- **O que a mudança não identifica:** com um perfil livre em cada relógio e a diferença entre eles mudando uma vez só, uma tendência suave ao longo do dia (ou uma alternância entre meias horas vizinhas) cabe em qualquer um dos dois perfis. É preciso restringir um deles, por exemplo a poucos eventos de Nova York escolhidos antes de olhar os dados.
- **Placebo:** repetir a análise onde a causa está ausente, onde o efeito não deveria aparecer. Se aparece, o efeito medido vem de outra coisa. O nome vem dos ensaios clínicos, em que um grupo recebe um comprimido sem o princípio ativo.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 11), com a abertura de Nova York às 10h30 de Brasília em outubro e às 11h30 em novembro, a meia hora da abertura tem volatilidade 35,704% maior no WIN (erro-padrão do log de 0,042). No placebo, em 26/11, Dia de Ação de Graças, com a bolsa de Nova York fechada, o contraste da abertura no WIN foi de 0,174, contra uma média de 0,445 nos outros pregões com o relógio de novembro; 4 de 22 ficaram abaixo dele: vai na direção esperada, com um pregão só. No [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 2), o placebo confere os próprios testes: os sinais de um pregão aplicados aos retornos de outro dão um mundo com as mesmas regras e nenhum efeito, em que se mede a taxa real de falsos positivos de cada procedimento. Com o Bonferroni, ela fica em 0,021 nos p-valores por pregões e em 0,969 nos p-valores por minutos.

---

## Aprendizado estatístico (ISLP cap. 2)

### f(X), erro redutível e erro irredutível (*reducible* e *irreducible error*)
O ponto de partida do curso é **Y = f(X) + ε**. O melhor palpite para Y quando se conhece X é f(x) = E[Y | X = x], a média de Y entre os casos com aquele x. Essa f ideal se chama **função de regressão**, e é ela que minimiza o erro quadrático médio. O erro de um modelo tem duas partes: a **redutível**, que vem de estimar f mal e diminui com um modelo melhor, e a **irredutível**, que é a variância de ε. Essa segunda nenhum modelo elimina, porque ε depende de coisas que não estão em X.
- **Por que importa:** em retornos de curto prazo, quase todo o erro é irredutível.
- **Limitação:** o erro só é "irredutível" em relação às features escolhidas. Com outra informação, parte dele poderia ser explicada.
- **Aqui:** seção 1 do [notebook do cap. 2](notebooks/ch02_statistical_learning.ipynb). A direção do próximo minuto é quase toda irredutível, e a intensidade não.

### Flexibilidade de um modelo (*flexibility*)
O quanto um modelo consegue se dobrar para seguir os dados. Uma reta é pouco flexível, porque só tem inclinação e intercepto. Um KNN com K=1 é flexível ao extremo, porque cada previsão copia o ponto mais próximo. Mais flexibilidade significa menos viés e mais variância.
- **Aqui:** no KNN, a flexibilidade é 1/K. Os gráficos do [notebook do cap. 2](notebooks/ch02_statistical_learning.ipynb) usam 1/K no eixo horizontal.

### Modelo paramétrico (estruturado) × não paramétrico (*parametric* × *non-parametric*)
Um modelo **paramétrico** supõe uma forma para f (por exemplo, uma reta) e estima poucos números. É estável, mas erra se a forma estiver errada. Um modelo **não paramétrico**, como o KNN, não supõe forma nenhuma. Ele se adapta melhor, mas precisa de muito mais dados e sofre com muitas features.
- **Exemplo intermediário:** o modelo **quadrático** (y = b0 + b1·x + b2·x²) continua paramétrico e é estimado como uma regressão linear, mas consegue fazer curva.
- **Aqui:** na seção 1 do [notebook do cap. 2](notebooks/ch02_statistical_learning.ipynb), reta, parábola e KNN aparecem lado a lado.

### Interpretabilidade, parcimônia e caixa-preta (*interpretability*, *parsimony*, *black box*)
Quanto mais flexível o modelo, mais difícil entender *por que* ele prevê o que prevê. Uma regressão linear mostra o efeito de cada feature num coeficiente. Um KNN ou um boosting (cap. 8) são **caixas-pretas**. **Parcimônia** é preferir o modelo mais simples, com menos features, quando ele prevê quase tão bem quanto o complexo.
- **Aqui:** na seção 5, uma linear com só 3 features (as defasagens de |ret|) chega a 11,8% de R² no WDO, perto dos 12,3% do melhor KNN (escolhido olhando o teste).

### KNN (K vizinhos mais próximos; *K-nearest neighbors*)
Para prever num ponto x, o KNN pega os K exemplos do treino mais próximos de x. Na **regressão**, tira a média do Y deles. Na **classificação**, escolhe a classe mais frequente entre eles. É a forma mais direta de estimar E[Y | X = x].
- **Limitação:** usa distância, então as features precisam estar na mesma escala (ver padronização). Também sofre com a maldição da dimensionalidade.
- **Aqui:** `KNeighborsRegressor` e `KNeighborsClassifier` (scikit-learn) no [notebook do cap. 2](notebooks/ch02_statistical_learning.ipynb).

### Viés de borda do KNN (*boundary bias*)
Nas pontas da faixa de x, os K vizinhos mais próximos ficam todos de um lado só. No extremo superior, por exemplo, eles têm x menor que o ponto previsto. A média deles puxa a previsão para o centro, e a curva estimada "achata" nas bordas mesmo quando a relação verdadeira não achata. Quanto maior o K, maior o efeito.
- **Aqui:** no WIN, para os minutos do 0,1% maior \|retorno\| (57 bps em média), o KNN com K=500 prevê 9 bps no minuto seguinte, enquanto a média real é 22 bps ([notebook do cap. 2](notebooks/ch02_statistical_learning.ipynb), seção 1).

### Padronização (*standardization*)
Subtrair a média e dividir pelo desvio-padrão de cada feature, para que todas fiquem na mesma escala. Sem isso, no KNN, uma feature medida em minutos (0 a 560) dominaria outra medida em bps (0 a 10) só por causa da unidade. A média e o desvio-padrão vêm **só do treino**, para não vazar informação do teste.
- **Na validação cruzada:** padronizar a base inteira antes de dividir em folds deixa as partes de validação influenciarem a escala do ajuste. O vazamento é pequeno (não usa y), mas a regra é a mesma da seleção de features. Com `make_pipeline(StandardScaler(), modelo)` dentro do `cross_val_score`, o scikit-learn refaz a padronização em cada fold.
- **Aqui:** `StandardScaler` antes de cada KNN.

### Treino × teste (*training* × *test set*) e MSE
O modelo é ajustado no **treino** e avaliado no **teste**, que são dados que ele não viu. O **MSE** (*mean squared error*) é a média dos erros ao quadrado. O MSE de treino sempre cai quando o modelo fica mais flexível. O que interessa é o de teste.

### Overfitting (sobreajuste)
Quando o modelo decora o ruído do treino: erro de treino baixo e erro de teste alto.
- **Aqui:** o KNN com K=1 tem erro de treino zero e é o pior modelo no teste, com R² fora da amostra de −87% a −98% na direção.

### Trade-off viés-variância (*bias-variance trade-off*)
O erro de teste esperado é a soma de três partes: **viés²**, o erro por o modelo ser simples demais para a forma verdadeira de f; **variância**, o quanto a previsão muda se o modelo for treinado em outra amostra; e o **erro irredutível**. Aumentar a flexibilidade troca viés por variância. O ótimo fica no meio, e por isso a curva de erro de teste tem forma de "U".
- **Aqui:** na seção 3.1 do [notebook do cap. 2](notebooks/ch02_statistical_learning.ipynb), uma simulação com f conhecido mede as três partes separadamente.

### Maldição da dimensionalidade (*curse of dimensionality*)
Com muitas features, os pontos ficam espalhados e até os "vizinhos mais próximos" estão longe. Métodos locais, como o KNN, pioram rápido.
- **Aqui:** com 9 features, o raio da vizinhança que contém 10% dos minutos já cobre ~60% da distância típica entre dois minutos quaisquer. Com 50 features de ruído, o KNN perde metade ou mais do R² e a regressão linear quase nada.

### R² fora da amostra (*out-of-sample R²*; MSE relativo)
MSE relativo = MSE do modelo no teste / MSE do chute ingênuo (prever sempre a média do treino). R² fora da amostra = 1 − MSE relativo: quanto do erro do chute ingênuo o modelo elimina em dados que não viu. Se for positivo, o modelo acrescenta informação. Se for negativo, ele é **pior** do que não saber nada, algo que o R² dentro da amostra nunca mostra: no ajuste, a regressão linear sempre pode zerar os coeficientes e reproduzir a média, mas no teste não há essa garantia. É a medida usual na literatura de previsão de retornos (Campbell e Thompson, 2008), em que a maioria dos preditores publicados tem R² fora da amostra negativo (Welch e Goyal, 2008).
- **Como ler um valor negativo:** perto de zero (como −0,03% ou −0,4%), é empate com o chute ingênuo, ou seja, não há sinal e o modelo só paga a variância de estimar parâmetros. Muito negativo, é sobreajuste: o modelo copiou ruído do treino. Uma referência: prever com o valor de um minuto sorteado ao acaso dá MSE de cerca de 2 vezes a variância, ou R² de cerca de −100%.
- **Aqui:** no [cap. 2](notebooks/ch02_statistical_learning.ipynb), a direção tem R² de 0,00% a −0,16% com 1 feature (empate) e de −87% a −98% com o KNN de K=1 (sobreajuste).
- **No [cap. 10](notebooks/ch10_deep_learning.ipynb)** (seção 10.1): na volatilidade dos próximos 30 minutos do WDO, a autorregressão por mínimos quadrados com 307 coeficientes tem R² de 44,03% na validação e de −4,61% no teste; com ridge (λ = 10.000), 61,26%. A validação, num bloco só, não detectou o sobreajuste.

### Taxa de erro (*error rate*) e chute ingênuo (*baseline*)
Na classificação, a **taxa de erro** é a fração de previsões erradas. O **chute ingênuo** é prever sempre a mesma classe, normalmente a mais comum no treino. Um classificador só tem valor se errar menos que isso.
- **Aqui:** no [cap. 2](notebooks/ch02_statistical_learning.ipynb), a referência é o chute constante que erra menos no teste, a mais exigente possível. Com classes empatadas no treino (corte na mediana), a regra da classe mais comum vira um desempate arbitrário: no WDO, apontaria "sempre calmo", que erraria 50,4%, contra 49,6% de "sempre agitado".

### Classificador de Bayes e erro de Bayes (*Bayes classifier*, *Bayes error rate*)
O classificador de Bayes escolhe, para cada x, a classe mais provável, P(Y | X = x). Ele tem o menor erro possível, o **erro de Bayes**, que é o erro irredutível da classificação. Na prática, P(Y | X) é desconhecida, então ele serve de referência teórica. O KNN tenta aproximá-lo.
- **Fronteira de decisão de Bayes:** o conjunto de pontos x em que duas classes empatam em probabilidade (com duas classes, onde P = 0,5). De um lado da fronteira o classificador escolhe uma classe; do outro, a outra.
- **Aqui:** na seção 4.2, uma simulação em que P(Y | X) é conhecida. A fronteira é `abs_ret` ≈ 3,25 bps, o erro de Bayes é 41,8%, e o melhor KNN chega a 42,6%.

### Probabilidade estimada e calibração (*calibration*)
Além da classe, um classificador pode dar a probabilidade de cada classe (no KNN, a fração de vizinhos de cada classe). Uma probabilidade é **calibrada** quando, entre os casos com p̂ ≈ 0,7, cerca de 70% são de fato daquela classe. Um modelo pode **ordenar** bem os casos (os de p̂ alto são mais arriscados que os de p̂ baixo) e mesmo assim errar o **nível** das probabilidades.
- **Por que importa:** decisões de risco e de tamanho de posição usam a probabilidade, não só a classe.
- **Aqui:** na seção 4.1, o KNN ordena bem os minutos por chance de agitação, mas o nível depende do regime: com 22 pregões, num teste mais calmo que o treino, ele superestimava a chance; com 27, num teste mais agitado, subestimava um pouco; com 32, num teste de agitação parecida com a do treino, o nível bate no WDO.


---

## Regressão linear (ISLP cap. 3)

### Erro-padrão residual (*residual standard error*, RSE)
O desvio-padrão do erro da regressão: quanto o Y real se afasta, tipicamente, da reta ajustada, na unidade de Y.
- **Aqui:** 2,6 bps (WDO) e 4,1 bps (WIN) na regressão do \|retorno\| seguinte sobre o atual, do tamanho do próprio \|retorno\| típico ([notebook do cap. 3](notebooks/ch03_linear_regression.ipynb), seção 1).

### Intervalo de confiança (*confidence interval*)
A faixa que, com 95% de confiança, contém o valor verdadeiro de um coeficiente: aproximadamente o coeficiente ± 2 erros-padrão. Se o intervalo não inclui zero, o coeficiente é significativo a 5%.
- **Interpretação:** o parâmetro verdadeiro é fixo; quem é aleatório é o intervalo, que depende da amostra. Os 95% descrevem o **procedimento**: em amostragens repetidas, 95% dos intervalos construídos assim contêm o valor verdadeiro. Depois de calculado (por exemplo, de 0,4 a 0,5), o intervalo contém ou não o parâmetro; dizer "há 95% de probabilidade de o parâmetro estar entre 0,4 e 0,5" é a leitura bayesiana, não a do intervalo de confiança.
- **Teste de hipótese:** os valores b em que $H_0: \beta = b$ **não** é rejeitada a 5% (bilateral) são exatamente os do intervalo de 95%. Com $\hat\beta = 0{,}5$ e erro-padrão 0,2, vão de 0,108 a 0,892.
- **Aqui:** com erros HAC, o efeito do \|retorno\| atual no WDO fica entre 0,26 e 0,34 bp por bp.

### Intervalo de confiança × intervalo de previsão (*confidence* × *prediction interval*)
O intervalo de **confiança** de uma previsão diz onde está a *média* de Y para aquele x. O intervalo de **previsão** diz onde deve cair *um* Y individual, e por isso inclui o erro irredutível e é muito mais largo.
- **Aqui:** num minuto de 5 bps no WDO, a média do seguinte está entre 3,1 e 3,4 bps, mas o intervalo de previsão vai de −1,9 a 8,3 bps. O valor negativo, impossível para um \|retorno\|, mostra que a premissa de erros normais não vale para estes dados.

### Teste F (*F-test*)
Testa várias hipóteses ao mesmo tempo. A versão **global** pergunta se *todos* os coeficientes são zero, ou seja, se o modelo não explica nada. A versão **de grupo** pergunta se um subconjunto de features, junto, não acrescenta nada. O teste t olha um coeficiente de cada vez; o F olha o conjunto.
- **Aqui:** as quatro features de direção, juntas, quase não explicam a intensidade (p-valor de 0,18 no WDO e 0,054 no WIN); as defasagens de \|retorno\|, juntas, explicam (p-valor ≈ 0).

### Confusão (*confounding*; regressão simples × múltipla)
Uma feature pode parecer importante sozinha só porque é correlacionada com outra que de fato explica Y. Na regressão múltipla, que mantém as outras fixas, o efeito dela some. É o exemplo do jornal no livro.
- **Aqui:** no WIN, o volume tem coeficiente +1,19 sozinho e −0,15 (não significativo) quando entram o \|retorno\| e o horário.

### Variável qualitativa (*qualitative predictor*) e *dummy*
Uma variável de categorias (como a faixa de horário) entra na regressão como várias *dummies* (0 ou 1), uma por categoria, menos uma: a **categoria de referência**. Cada coeficiente é a diferença em relação a ela.
- **Por que uma a menos:** com uma dummy para cada categoria, a soma delas é sempre 1, igual à coluna do intercepto. É colinearidade perfeita (a "armadilha das dummies"), e os coeficientes não podem ser estimados.
- **Leitura dos p-valores:** cada p-valor testa uma categoria **contra a referência**, e muda se a referência mudar; as previsões não mudam. Para saber se a variável importa como um todo, o certo é o teste F das dummies juntas. Uma dummy não significativa não prova que a diferença é zero: o intervalo de confiança pode ir para os dois lados (no exemplo de etnia da base Credit, o intervalo da dummy de caucasianos vai de −124 a +99 dólares).
- **Previsão:** usa os coeficientes estimados, significativos ou não. A previsão de cada categoria é a média de Y nela; tirar a variável do modelo faz todos receberem a média geral, e não o valor da referência.
- **Aqui:** faixas de horário com a primeira meia hora como referência, e uma dummy para 26/10, que vale +2,1 bps (WDO) e +4,9 bps (WIN) de agitação.

### Interação (sinergia; *interaction*) e princípio hierárquico (*hierarchical principle*)
Um termo X1 × X2 permite que o efeito de X1 dependa do valor de X2. Pelo **princípio hierárquico**, se a interação entra, os efeitos principais (X1 e X2 sozinhos) também entram, mesmo que não sejam significativos.
- **Aqui:** \|retorno\| × volume tem sinais opostos: positivo no WDO e negativo no WIN. Nos dois, é significativo no treino e piora a previsão fora da amostra.

### Centralização (*centering*)
Subtrair a média de uma variável antes de usá-la numa interação ou num polinômio. Não muda o ajuste nem as previsões, só a leitura dos coeficientes: com X2 centralizado, o coeficiente de X1 passa a ser o efeito de X1 no valor médio de X2, em vez de no X2 = 0, que pode nem existir.
- **Aqui:** `log_vol_c`. Sem centralizar, o coeficiente de `abs_ret` nos modelos com interação seria o efeito num minuto com volume de 1 contrato.

### Heterocedasticidade (*heteroscedasticity*) e teste de Breusch-Pagan
Heterocedasticidade é a variância do erro mudar com o nível de X ou do valor ajustado; no gráfico de resíduos, aparece como um funil. O teste de **Breusch-Pagan** verifica isso formalmente. Ela não enviesa os coeficientes, mas deixa o erro-padrão comum errado.
- **Aqui:** forte nos dois ativos (p-valor ≈ 0). É o principal motivo de o erro-padrão HAC sair mais que o dobro do comum.

### Estatística de Durbin-Watson (*Durbin-Watson statistic*)
Mede a autocorrelação de primeira ordem dos resíduos: 2 indica erros independentes, abaixo de 2 autocorrelação positiva e acima de 2 negativa.
- **Aqui:** 2,0 nos dois ativos. A autocorrelação dos erros é desprezível.

### Resíduo estudentizado (*studentized residual*; outliers)
O resíduo dividido pelo seu próprio erro-padrão. Com erros normais, só 0,27% passariam de 3 em valor absoluto; muito mais do que isso indica caudas gordas ou outliers.
- **Aqui:** 1,5% nos dois ativos, de 5 a 6 vezes o esperado numa normal.

### Alavancagem (*leverage*)
O quanto os valores de X de uma observação são incomuns em relação aos outros. Observações de alavancagem alta podem, sozinhas, puxar a reta. A média é (p + 1)/n.
- **Aqui:** 2,6% (WDO) e 3,0% (WIN) dos minutos têm mais de 3 vezes a alavancagem média.

### Distância de Cook (*Cook's distance*; influência)
Combina resíduo e alavancagem e mede quanto os coeficientes mudam se a observação for retirada.
- **Aqui:** a maioria dos minutos mais influentes é de 26/10 (56% no WDO e 75% no WIN; no WDO, outros 15% são de 19/11). Sem o 1% mais influente, o coeficiente linear do \|retorno\| no WIN cai de 0,063 para 0,011.

### Colinearidade (*collinearity*) e VIF
Colinearidade é quando features são tão correlacionadas que o modelo não consegue separar o efeito de cada uma, e os erros-padrão explodem. O **VIF** (*variance inflation factor*) diz quantas vezes a variância de um coeficiente aumenta por causa disso; o livro considera problemático acima de 5 a 10.
- **Aqui:** o VIF fica entre 1,0 e 1,8 nas 9 features. Não há colinearidade séria; a mudança do coeficiente do volume no WIN é confusão.

---

## Classificação (ISLP cap. 4)

### Modelo de probabilidade linear (*linear probability model*)
Regressão linear com Y codificado como 0 ou 1. A previsão estima P(Y = 1 | X), mas pode sair abaixo de 0 ou acima de 1. Com três ou mais classes, codificá-las como números impõe uma ordem e um espaçamento arbitrários.
- **Aqui:** 13% a 14% das previsões para `extremo` ficam abaixo de zero; com três classes, trocar a ordem da codificação muda a previsão de todos os minutos.

### Regressão logística (*logistic regression*)
Modela a probabilidade de uma classe com uma curva em S, sempre entre 0 e 1: $p(X) = e^{\beta_0 + \beta_1 X} / (1 + e^{\beta_0 + \beta_1 X})$. Equivale a dizer que o log da chance é linear em X.
- **O que é linear:** o **logit** é linear em X; a **probabilidade** não é. O mesmo vale para o discriminante do LDA: as fronteiras são lineares, as probabilidades não.
- **Ponto de 50%:** a probabilidade é 0,5 quando o expoente é zero, ou seja, em $X = -\beta_0/\beta_1$. No exemplo de default do livro ($\beta_0 = -10{,}65$, $\beta_1 = 0{,}0055$), num saldo de ~US$ 1.937.
- **Classificar:** a saída do modelo é uma probabilidade; o rótulo sai de um limiar (por padrão, 0,5). No scikit-learn, `predict_proba` devolve a probabilidade e `predict`, a classe.
- **Aqui:** a chance de o próximo minuto ser agitado cresce com o \|retorno\| atual; a curva acompanha os dados até o percentil 99.

### Chance (*odds*), log da chance (*logit*) e razão de chances (*odds ratio*)
A **chance** é $p/(1-p)$: chance 1 é 50%, chance 3 é 75%. O **log da chance** (*log-odds* ou *logit*) vai de −∞ a +∞. Na logística, cada unidade a mais de X **multiplica a chance** por $e^{\beta}$, a **razão de chances**. O efeito sobre a probabilidade não é constante: depende de onde se está na curva.
- **Aqui:** cada bp de \|retorno\| atual multiplica a chance de agitação por 1,17 (WDO) e 1,11 (WIN).

### Máxima verossimilhança (*maximum likelihood*)
Escolhe os parâmetros que tornam os dados observados mais prováveis. Na logística, não há fórmula fechada: o computador procura o máximo da log-verossimilhança, que é uma função côncava (um único pico). Na regressão linear com erros normais, coincide com os mínimos quadrados.
- **IRLS:** o algoritmo usual para a logística (o do `glm` do R, por exemplo) resolve uma sequência de mínimos quadrados ponderados (*iteratively reweighted least squares*). O critério continua sendo a verossimilhança; dizer que a logística é "ajustada por mínimos quadrados ponderados" é considerado errado.

### Teste de razão de verossimilhança (*likelihood ratio test*)
Compara a log-verossimilhança $\ell$ de dois modelos encaixados: $2(\ell_\text{maior} - \ell_\text{menor})$ segue uma qui-quadrado com tantos graus de liberdade quantos parâmetros a mais. É o análogo do teste F para modelos estimados por máxima verossimilhança.

### Teste de Wald (*Wald test*)
Testa se um ou vários coeficientes são zero usando as estimativas e sua matriz de covariância. Ao contrário do teste de razão de verossimilhança, aceita erros-padrão robustos (HAC).
- **Aqui:** o teste de "sobe × cai" do cap. 4 é um teste de Wald com erros HAC.

### Amostragem caso-controle (*case-control sampling*)
Em eventos raros, usar todos os casos e só uma amostra dos controles. Se o modelo logístico estiver certo, os coeficientes das features continuam corretos, e só o intercepto fica deslocado, por $\log\frac{\pi}{1-\pi} - \log\frac{\tilde\pi}{1-\tilde\pi}$ ($\pi$: fração de casos na população; $\tilde\pi$: na amostra). Os ganhos de precisão diminuem a cada controle a mais por caso.
- **Aqui:** no WIN, com 1 controle por caso e o intercepto corrigido, o modelo prevê 5,7% de extremos, contra 5,0% reais; o erro-padrão é ~2 vezes o de todos os minutos, e com 10 controles por caso fica 11% acima. Mas o modelo não está certo: o log da chance não é linear nas defasagens do \|retorno\|, e os coeficientes delas ficam 49% a 64% maiores na amostra caso-controle, em 48 ou 50 de 50 sorteios ([cap. 4](notebooks/ch04_classification.ipynb), seção 3.1).

### Logística multinomial (*multinomial logistic regression*) e softmax
Extensão da logística para K classes. Na versão com **classe de referência**, cada outra classe tem uma equação para o log da chance contra a referência. Na versão **softmax**, cada classe tem seus coeficientes, sem referência. As duas dão as mesmas probabilidades; só os coeficientes mudam.
- **Como rede neural:** é uma rede sem camada oculta, com softmax na saída e entropia cruzada como perda (ver [cap. 10](#rede-de-várias-camadas-multilayer-neural-network-softmax-e-entropia-cruzada)).
- **Aqui:** trocar a referência de `parado` para `cai` não muda nenhuma probabilidade prevista.

### Modelo generativo e teorema de Bayes (*generative model*, *Bayes' theorem*)
Em vez de modelar P(Y | X) diretamente, modela como X se distribui dentro de cada classe, $f_k(x)$, e a fração de cada classe, $\pi_k$ (a probabilidade *a priori*). O teorema de Bayes junta as duas partes: $P(Y=k \mid X=x) = \pi_k f_k(x) / \sum_l \pi_l f_l(x)$. LDA, QDA e naive Bayes são modelos generativos.

### Análise discriminante linear (*linear discriminant analysis*, LDA)
Modelo generativo que supõe X normal (multivariada) em cada classe, com médias diferentes e a **mesma** matriz de covariância. A fronteira entre classes é linear. Com duas classes e uma feature, a fronteira é $(\mu_0+\mu_1)/2 + \frac{\sigma^2}{\mu_1-\mu_0}\log\frac{\pi_0}{\pi_1}$; com classes do mesmo tamanho, é a média de X.
- **Aqui:** apesar de o \|retorno\| ser muito assimétrico, o LDA dá quase o mesmo log da chance que a logística (correlação de 0,996 nos dois ativos, no teste).

### Discriminante de Fisher (*Fisher's discriminant*)
Com K classes, o LDA encontra K − 1 direções que melhor separam as médias das classes em relação à variação dentro delas. Projetar os dados nessas direções dá um gráfico em que classes separáveis aparecem como nuvens distintas.
- **Aqui:** para a direção do próximo minuto, as três nuvens se sobrepõem por inteiro.

### Análise discriminante quadrática (*quadratic discriminant analysis*, QDA)
Como o LDA, mas com uma matriz de covariância por classe. A fronteira vira quadrática. É mais flexível e tem muito mais parâmetros (com 9 features, 45 variâncias e covariâncias por classe), então precisa de mais dados.

### Naive Bayes
Modelo generativo que supõe as features **independentes dentro de cada classe**: $f_k(x)$ vira o produto das distribuições de cada feature, que podem ser normais ou estimadas sem forma imposta (por exemplo, por histograma). A hipótese raramente é verdadeira, mas reduz muito a variância.
- **Relação com a QDA:** o naive Bayes gaussiano é uma QDA com as covariâncias dentro de cada classe fixadas em zero (matriz diagonal). É um caso particular dela, então a QDA é sempre a classe de modelos mais flexível; em troca, estima só p variâncias por classe, contra p(p + 1)/2.
- **Aqui:** a hipótese é falsa (correlações de 0,21 a 0,48 dentro das classes), e mesmo assim o naive Bayes é o melhor método com poucos dados de treino. Com milhares de minutos, o viés aparece, e ele fica de 2,0 a 4,4 pontos atrás do LDA.

### Matriz de confusão (*confusion matrix*)
Tabela que cruza a classe real com a prevista. Separa os dois tipos de erro: **falso positivo** (marcar como positivo o que não era) e **falso negativo** (deixar passar um positivo).

### Sensibilidade, especificidade e precisão (*sensitivity*, *specificity*, *precision*)
**Sensibilidade:** fração dos positivos reais que o modelo marcou. **Especificidade:** fração dos negativos reais que ele deixou de marcar. **Precisão:** fração dos marcados que eram positivos. A taxa de falsos positivos é 1 − especificidade.
- **Como não confundir:** o que muda é o denominador. As taxas de falsos positivos e de falsos negativos dividem pela **classe real** (a linha da matriz); a precisão divide pela **classe prevista** (a coluna). Com 9.000 verdadeiros negativos, 300 falsos positivos, 200 falsos negativos e 500 verdadeiros positivos: taxa de falsos positivos = 300 / 9.300 ≈ 3,2% ("dos negativos, quantos acusei"); 1 − precisão = 300 / 800 = 37,5% ("dos que acusei, quantos eram negativos"); taxa de falsos negativos = 200 / 700 ≈ 28,6%.

### Limiar de decisão (*decision threshold*)
A probabilidade a partir da qual o modelo marca "positivo". Com 0,5, minimiza o erro total; em eventos raros, isso costuma deixar passar quase todos os positivos. Baixar o limiar troca falsos negativos por falsos positivos; o limiar certo depende do custo de cada erro.
- **Aqui:** com 0,5, o modelo identifica 3% dos minutos extremos do WDO; com 0,10, 43%, ao custo de marcar 18% dos minutos.

### Curva ROC e AUC
A **curva ROC** mostra a sensibilidade contra a taxa de falsos positivos para todos os limiares. A **AUC** é a área sob ela: 0,5 é um chute, 1 é separação perfeita. Também é a probabilidade de um positivo sorteado receber probabilidade maior que um negativo sorteado. Não depende do limiar nem do nível das probabilidades, só da ordem.
- **Aqui:** na logística, AUC de 0,74 a 0,76 para `extremo` e de 0,655 a 0,663 para `agitado`.

### Separação perfeita (*perfect separation*)
Quando uma feature separa as classes sem erro, a verossimilhança da logística cresce sem limite com o coeficiente: não existe máximo, e as estimativas e os erros-padrão explodem. O LDA não tem esse problema, mas depende da hipótese de normalidade para pôr a fronteira no lugar certo.
- **Aqui:** num alvo separado de propósito, o coeficiente da logística vai a 3.476 (erro-padrão de 2.497), e a fronteira do LDA, puxada pela assimetria, erra 15% no treino.

### Modelo linear generalizado (*generalized linear model*, GLM) e função de ligação (*link function*)
Família que inclui as regressões linear, logística e de Poisson: Y vem de uma distribuição conhecida (normal, Bernoulli, Poisson), e uma função da média de Y, a **função de ligação** (identidade, logit, log), é linear nas features. A estimação é por máxima verossimilhança.

### Regressão de Poisson (*Poisson regression*)
GLM para contagens: Y segue uma Poisson com média $\lambda(X)$, e $\log\lambda(X)$ é linear em X. As previsões são sempre positivas, e cada unidade a mais de uma feature multiplica a média por $e^{\beta}$. A Poisson supõe variância igual à média.
- **Aqui:** o número de negócios do próximo minuto, com elasticidade de ~0,5 em relação ao número de negócios do minuto atual.

### Sobredispersão (*overdispersion*)
Quando a variância de uma contagem é maior que a média, contra o que a Poisson supõe. Os coeficientes continuam válidos, mas os erros-padrão da Poisson ficam pequenos demais, por um fator próximo da raiz da dispersão (qui-quadrado de Pearson / graus de liberdade). Corrige-se com erros-padrão robustos ou com a quase-Poisson.
- **Aqui:** a variância do número de negócios é de 1.005 (WDO) a 5.661 (WIN) vezes a média, e os erros-padrão da Poisson são de 20 a 67 vezes menores que os HAC.

### Mudança de prior × mudança de covariáveis (*prior shift* × *covariate shift*)
Duas formas de o mundo do teste diferir do treino. Na **mudança de prior**, muda só a frequência das classes, e a distribuição das features dentro de cada classe fica igual; aí basta corrigir o intercepto da logística: $\text{logit}\,\tilde p = \text{logit}\,p + \log\frac{\pi_\text{novo}}{1-\pi_\text{novo}} - \log\frac{\pi_\text{treino}}{1-\pi_\text{treino}}$ (a mesma fórmula do caso-controle). Na **mudança de covariáveis**, mudam as features, e $P(Y \mid X)$ fica igual; aí o modelo acompanha sozinho, e corrigir o intercepto conta o efeito duas vezes.
- **Aqui:** no [cap. 4](notebooks/ch04_classification.ipynb) (seção 12), o teste teve quase o dobro de minutos extremos no WDO, e a logística já subiu a probabilidade média de 5,0% para 6,5%, porque os \|retornos\| do teste eram maiores; a correção pela frequência dos 5 pregões anteriores piorou o log-loss de `agitado` nos dois ativos. Dia a dia (walk-forward), corrigir pela frequência do pregão anterior fez a logística do WDO passar de +0,6 para +1,9 ponto sobre o melhor chute de cada dia. No [cap. 9](notebooks/ch09_svm.ipynb) (seção 13), uma variante escolhe a constante somada ao logit de cada pregão do teste para que, no pregão anterior, a probabilidade média prevista iguale a frequência observada; por mirar a probabilidade prevista, e não a frequência das classes, não conta duas vezes o que as features já moveram. É a melhor recalibração no minuto agitado do WDO (o log-loss da logística do HAR cai de 0,6666 para 0,6514, 6,5 erros-padrão), e ali não houve mudança de prior: a frequência de minutos agitados foi de 50,41% no teste, contra 49,94% no treino, mas a probabilidade média prevista foi de 56,29% a 58,60%. As features indicaram mais agitação do que houve. No WIN, em que o nível já estava quase certo, piora pouco (no máximo 1,5 erro-padrão).

### Log-loss (entropia cruzada; *cross-entropy*) e Brier
Medidas de quão boas são as **probabilidades**, e não só as classes. **Log-loss:** $-\frac1n\sum[y\log p + (1-y)\log(1-p)]$; pune muito uma probabilidade confiante e errada. **Brier:** $\frac1n\sum(p-y)^2$, o erro quadrático da probabilidade. Nos dois, menor é melhor.
- **Aqui:** na seção 12 do cap. 4, a correção de intercepto melhora o log-loss de `extremo` no WDO (0,2918 para 0,2902) e piora o Brier (0,0810 para 0,0828): a conclusão pode depender da medida.

### Inclinação de calibração (*calibration slope*)
O coeficiente de uma logística de y sobre logit(p) num conjunto novo. Vale 1 quando as probabilidades têm a forma certa. Abaixo de 1, o modelo é confiante demais (probabilidades altas altas demais, baixas baixas demais); acima de 1, tímido demais. Uma correção só de intercepto não muda a inclinação.
- **Aqui:** 0,71 para `extremo` no WDO e 0,86 no WIN. No WDO, o erro de calibração que sobra é de forma, não de nível. No [cap. 7](notebooks/ch07_beyond_linearity.ipynb) (seção 11), o GAM logístico do WIN fica com 0,79 em `extremo`: confiante demais. No [cap. 9](notebooks/ch09_svm.ipynb) (seção 13), a inclinação fora da dobra no treino nem sempre se repete no teste: em `extremo` no WIN, a logística do HAR tem 0,66 fora da dobra e 1,09 no teste, e o escalonamento de Platt, que corrige a inclinação, piora o log-loss em 6,2 erros-padrão.

### Decomposição do Brier (*Brier score decomposition*) e diagrama de calibração (*reliability diagram*)
Com as probabilidades agrupadas em faixas, o Brier se divide, aproximadamente, em **calibração − resolução + incerteza** (Murphy, 1973).
- **Calibração** (*reliability*): o quanto a probabilidade média de cada faixa erra a frequência observada nela. Menor é melhor.
- **Resolução** (*resolution*): o quanto as frequências das faixas se afastam da frequência geral, ou seja, o quanto o modelo separa casos de risco diferente. Maior é melhor; é a parte do Brier ligada à ordenação, que a AUC mede.
- **Incerteza** (*uncertainty*): $\bar o(1-\bar o)$, com $\bar o$ a frequência do evento; não depende do modelo.

O **diagrama de calibração** mostra, para cada faixa, a frequência observada contra a probabilidade média; um modelo calibrado fica sobre a diagonal.
- **Aqui:** no [cap. 7](notebooks/ch07_beyond_linearity.ipynb) (seção 11), o GAM logístico do WIN reduz o termo de calibração de `agitado` de 2,95 para 0,90 (×1.000) e deixa a resolução quase igual (24,70 e 24,74): melhora as probabilidades sem mudar a AUC.

---

## Reamostragem (ISLP cap. 5)

### Abordagem do conjunto de validação (*validation set approach*)
Dividir os dados em duas partes, ajustar o modelo numa e medir o erro na outra. É simples, mas a estimativa muda bastante de uma divisão para outra, e o modelo é ajustado com só parte dos dados.
- **Aqui:** no [cap. 5](notebooks/ch05_resampling.ipynb) (seção 1), o R² de validação de um polinômio de grau 1 vai de 6,2% a 10,7% (WDO) entre 10 divisões por minuto e de 3,5% a 11,4% entre 10 divisões por pregão.

### Validação cruzada k-fold (*k-fold cross-validation*)
Dividir os dados em k grupos; cada grupo é validado uma vez, com o modelo ajustado nos outros k − 1, e a estimativa do erro junta as k validações. Usa todos os dados para ajustar e para validar. O livro recomenda k = 5 ou 10: k pequeno superestima o erro (cada ajuste usa menos dados); k grande custa mais.
- **Aqui:** com k = 2, o erro estimado da regressão linear fica 5% a 7% acima do verdadeiro; com k = 10, a menos de 3% ([cap. 5](notebooks/ch05_resampling.ipynb), seção 4).

### LOOCV (*leave-one-out*) e o atalho da alavancagem
Validação cruzada com k = n: deixa uma observação de fora por vez. Em mínimos quadrados, não é preciso reajustar n vezes: o erro de deixar a observação i de fora é o resíduo comum dividido por $1 - h_i$, em que $h_i$ é a alavancagem.
- **Aqui:** a fórmula coincide com 300 reajustes feitos na marra; mas, numa série encadeada, deixar um minuto de fora não imita um dia novo: o LOOCV escolheu um polinômio de grau 5, que explode quando um bloco de pregões fica de fora (R² de −14% no WDO e −15.571% no WIN no 5-fold por pregões).

### Validação cruzada para séries temporais (*time-series cross-validation*): blocos e embargo (*blocking*, *embargo*)
Sortear observações coloca no ajuste vizinhos no tempo das observações de validação, e o modelo é premiado por "lembrar" deles (**vazamento**). As alternativas: validar **blocos** de tempo contíguos (aqui, pregões inteiros); acrescentar um **embargo**, que tira do ajuste o período logo depois do bloco validado (López de Prado, 2018); ou usar o **walk-forward**, que nunca ajusta com o futuro.
- **Aqui:** sortear minutos estima o R² do KNN 1,2 (WDO) e 3,2 pontos (WIN) acima dos blocos de pregões, e de 2,3 a 6,7 pontos acima do teste; os blocos ficam a 1,1 e 2,2 pontos do teste.

### Seleção dentro do fold (o jeito errado e o certo; *the wrong and right way to do cross-validation*)
Toda escolha feita olhando os dados (quais features usar, qual K, qual grau) faz parte do modelo e precisa ser refeita dentro de cada fold, só com o pedaço de ajuste. Escolher antes e validar depois faz o modelo parecer melhor do que é, mesmo sem sinal nenhum.
- **Consequências:** como a seleção é refeita em cada fold, cada fold pode escolher features diferentes; a validação cruzada escolhe o **número** de features, e as features do modelo final saem de uma última seleção com todos os dados. Feita do jeito errado, a validação favorece modelos complexos demais, porque as features escolhidas por acaso também "ajudam" nas partes de validação que influenciaram a escolha.
- **Aqui:** com 180 colunas de ruído puro e 3 pregões, escolher as 10 mais correlacionadas com o retorno seguinte antes da validação dá R² de +2,3% e +2,6%; escolhendo dentro de cada fold, −3,8% e −2,9%.

### Viés do erro de validação cruzada na escolha de modelos (*optimism*; maldição do vencedor, *winner's curse*)
Quando a validação cruzada é usada para **escolher** entre modelos, o erro estimado do escolhido tem dois vieses em sentidos opostos. **Para cima:** cada ajuste usa só parte dos dados (90% no 10-fold), e um modelo treinado com menos dados erra mais que o final. **Para baixo:** cada erro de validação tem ruído, e escolher o menor favorece o modelo que teve sorte, cuja estimativa saiu abaixo da verdadeira. Qual domina depende do caso, então o viés pode ir para qualquer lado. Os dois não se anulam de forma sistemática.
- **Por que a validação cruzada funciona mesmo assim:** para **escolher**, importa a ordem entre os modelos, e o viés para cima atinge todos de forma parecida. Para **medir** o erro do escolhido sem viés, é preciso um conjunto de teste que não participou da escolha, ou validação cruzada aninhada (*nested*).
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 7), as 6 regras descobertas pelo Benjamini-Hochberg no treino rendem, na mediana, 0,556 do resultado do treino nos 10 pregões de teste; as 2 sobreviventes do Holm, as de maior t, 0,113. Na seção 12, o [Bayes empírico](#bayes-empírico-e-fórmula-de-tweedie-empirical-bayes-tweedies-formula), só com o treino, previa 0,676.

### Bootstrap
Estimar a incerteza de uma estatística refazendo-a em muitas amostras sorteadas **com reposição** dos próprios dados, do mesmo tamanho da original; o desvio-padrão das estimativas é o erro-padrão. Não exige fórmula. Sortear observações soltas supõe que elas sejam independentes. Sortear pares (x, y) numa regressão reproduz o erro-padrão robusto à heterocedasticidade.
- **Bootstrap × validação cruzada × HAC:** a validação cruzada estima o erro de **previsão**, para escolher modelos; o bootstrap e o HAC estimam a **incerteza** de uma estimativa (erro-padrão, intervalo). O HAC corrige a fórmula; o bootstrap simula. Sozinho, o bootstrap não é bom para estimar erro de previsão (ver [out-of-bag](#out-of-bag-e-a-fração-de-632)).
- **Aqui:** na inclinação do cap. 3, o bootstrap comum dá 0,0181, quase igual ao HC1 (0,0176) e o dobro do clássico (0,0086) ([cap. 5](notebooks/ch05_resampling.ipynb), seção 7.2).

### Número de reamostragens (B), ruído de Monte Carlo e semente (*seed*)
Com n observações, existem $n^n$ amostras bootstrap possíveis, contando a ordem (3³ = 27 com n = 3). A média sobre todas elas, com pesos iguais, é o bootstrap "ideal", sem ruído; contar a ordem é o que dá a cada combinação o peso certo (ABC sai de 6 jeitos, AAA de 1). Como $n^n$ é astronômico, sorteiam-se **B** amostras (algumas centenas a 10 mil), uma estimativa de Monte Carlo do bootstrap ideal.
- **Ruído:** o erro do sorteio cai com $1/\sqrt{B}$: para reduzi-lo à metade, B precisa quadruplicar. O B necessário quase não depende de n, e sim do que se estima: algumas centenas bastam para um erro-padrão; intervalos por percentis, que dependem das caudas, pedem de 1.000 a 10.000. Aumentar B não reduz a incerteza de ter só n observações.
- **Semente:** o gerador de números aleatórios produz uma sequência fixada pelo ponto de partida, a semente. Fixá-la (`np.random.default_rng(0)`) faz qualquer pessoa sortear as mesmas B amostras e chegar ao mesmo número. Trocar de semente até o resultado agradar é uma forma de *data snooping*; se o resultado muda muito com a semente, o B é pequeno demais.

### Bootstrap estacionário (*stationary bootstrap*)
Variante do bootstrap por blocos em que o tamanho de cada bloco é sorteado (distribuição geométrica, com média L), o que deixa a estimativa menos sensível à escolha exata de L (Politis e Romano, 1994).
- **Aqui:** com média de 30 minutos, dando a volta dentro do pregão; numa simulação GARCH, cobre 86% no nível de volatilidade, perto dos blocos fixos de 50 passos.

### Intervalo de confiança bootstrap e cobertura (*bootstrap confidence interval*, *coverage*)
Dois jeitos simples: **normal** (estimativa ± 1,96 × erro-padrão bootstrap) e **percentil** (do percentil 2,5% ao 97,5% das estimativas reamostradas), que não supõe simetria. A **cobertura** é a fração das vezes em que o intervalo contém o valor verdadeiro; um intervalo de 95% correto cobre ~95%.
- **Aqui:** a curtose de 1 minuto do WIN tem intervalo percentil de 95% por pregões de 9,8 a 23,4, assimétrico em torno da estimativa de 18,9.

### Out-of-bag e a fração de 63,2%
A chance de uma observação entrar numa amostra bootstrap é $1 - (1 - 1/n)^n \to 1 - 1/e \approx 0{,}632$. Por isso, ajustar um modelo numa amostra bootstrap e medir o erro nos dados originais é otimista: 63% deles foram vistos no ajuste. Medir só nas observações que ficaram de fora (*out-of-bag*) corrige boa parte.
- **Nas árvores:** é a base do [erro out-of-bag](#erro-out-of-bag-out-of-bag-error) do bagging e da random forest.
- **Aqui:** com K = 1, o KNN pareceria ter R² de +48% no bootstrap ingênuo, −39,5% no out-of-bag e −70% no teste.

### Simulação de Monte Carlo (*Monte Carlo simulation*)
Gerar muitos conjuntos de dados artificiais de um modelo conhecido e aplicar o método a cada um. Como o valor verdadeiro é conhecido, dá para medir o viés e a cobertura do método, o que é impossível com os dados reais.
- **Aqui:** 300 séries GARCH de 2.000 passos mostram que o bootstrap comum cobre 58% no nível de volatilidade, e os blocos de 200 passos, 89%.

### Teste de permutação (*permutation test*)
Um teste de hipótese sem fórmula. Se os rótulos dos grupos não importassem (a hipótese nula), qualquer redistribuição deles entre as observações seria igualmente provável. Calcula-se a estatística (por exemplo, a diferença de médias) em todas as redistribuições possíveis, ou em milhares sorteadas, e o p-valor é a fração delas com estatística pelo menos tão extrema quanto a observada. Não supõe distribuição normal, mas exige que as unidades permutadas sejam trocáveis sob a nula. Com dados dependentes, permuta-se a unidade que pode ser tratada como independente: aqui, o pregão inteiro, e não o minuto. O passo a passo do livro e o uso com testes múltiplos estão no [cap. 13](#p-valor-por-reamostragem-re-sampling-p-value).
- **Aqui:** no [cap. 7](notebooks/ch07_beyond_linearity.ipynb) (seção 9), cada pregão vira um número (a agitação relativa das 10h30 às 11h30 menos a das 11h30 às 12h30). As 203.490 divisões dos pregões do treino em 8 "antes" e 13 "depois" da mudança de horário dos EUA dão p-valor de 0,00001 no WIN.

### Carteira de variância mínima (*minimum variance portfolio*)
Com dois ativos, a fração $\alpha = (\sigma_Y^2 - \sigma_{XY}) / (\sigma_X^2 + \sigma_Y^2 - 2\sigma_{XY})$ em X minimiza o risco $\text{Var}(\alpha X + (1-\alpha) Y)$. Com correlação negativa, a carteira tem risco bem menor que cada ativo.
- **Aqui:** com WDO e WIN, $\alpha$ = 0,644 no treino (desvio-padrão de 1 minuto de 2,33 bps, contra 3,71 e 5,72), e 0,570 no teste.

---

## Seleção e regularização (ISLP cap. 6)

### Seleção de subconjuntos (*subset selection*)
A primeira das três famílias de métodos do cap. 6: escolher só algumas das p features e ajustar mínimos quadrados com elas. Inclui a seleção do melhor subconjunto, que compara todos os modelos possíveis, e a seleção passo a passo, que acrescenta ou tira uma feature por vez. O tamanho do modelo é escolhido por Cp, AIC, BIC, R² ajustado ou validação cruzada. Em modelos de classificação, o papel do RSS é do **desvio** (*deviance*), −2 vezes a log-verossimilhança.
- **Aqui:** no [cap. 6](notebooks/ch06_model_selection.ipynb) (seções 1 e 2), com 12 e com 45 candidatas.

### Seleção do melhor subconjunto (*best subset selection*)
Para cada tamanho k, ajusta todos os modelos de mínimos quadrados com k das p features e fica com o de menor RSS; depois, escolhe o tamanho por um critério que estime o erro de teste. Com p features, são $2^p$ modelos: viável com 12 (4.096), impossível com 45 (~35 trilhões). Os melhores modelos de tamanhos vizinhos não precisam ter as mesmas features.
- **Aqui:** com 12 candidatas e o alvo de intensidade, o melhor modelo de 1 feature usa `media_30`, e o de 2, `media_30` e `amplitude`, nos dois ativos ([cap. 6](notebooks/ch06_model_selection.ipynb), seção 1).

### Seleção passo a passo (*stepwise selection*): para a frente e para trás (*forward*, *backward*)
**Para a frente:** começa sem features e acrescenta, a cada passo, a que mais reduz o RSS. **Para trás:** começa com todas e tira, a cada passo, a que menos aumenta o RSS (exige mais observações que features). Avaliam cerca de $p^2/2$ modelos em vez de $2^p$ (exatamente $1 + p(p+1)/2$, contando o modelo vazio: 466 com p = 30, contra mais de 1 bilhão), mas não garantem o melhor subconjunto: são [gulosas](#algoritmo-guloso-greedy-algorithm), e uma feature que entrou cedo nunca sai. As **abordagens híbridas** (*hybrid stepwise*) acrescentam features como a seleção para a frente, mas podem tirar, a cada passo, uma que deixou de ajudar.
- **Aqui:** com 45 candidatas, as duas chegam quase aos mesmos modelos; quando os conjuntos diferem, o RSS fica a menos de 0,6% um do outro.

### Cp, AIC, BIC e R² ajustado (*adjusted R²*)
Ajustam o erro de treino pelo tamanho do modelo, para comparar modelos com números diferentes de features sem um conjunto de validação. Com d features e $\hat\sigma^2$ estimado no modelo completo: $C_p = (RSS + 2d\hat\sigma^2)/n$; o AIC é proporcional ao Cp na regressão linear; $BIC = (RSS + \log(n)\, d\,\hat\sigma^2)/n$, que penaliza mais quando n > 7; R² ajustado $= 1 - \frac{RSS/(n-d-1)}{TSS/(n-1)}$. Supõem erros independentes e de variância constante.
- **Limitação:** a penalidade vale para um modelo escolhido de antemão. Quando o modelo é o melhor de uma busca (como na seleção passo a passo), a feature que entra é a melhor entre muitas inúteis, e o ganho dela por acaso é maior do que o critério cobra.
- **Aqui:** na direção do próximo minuto, sem sinal, Cp e R² ajustado escolhem de 18 a 27 features, com R² no teste de −0,68% a −2,64%; o BIC escolhe 2 e 6 ([cap. 6](notebooks/ch06_model_selection.ipynb), seção 2).

### Regra de um erro-padrão (*one-standard-error rule*)
Entre os modelos cujo erro de validação cruzada fica a até um erro-padrão do melhor, escolher o mais simples. O erro-padrão é o desvio-padrão do erro entre os folds dividido por √k.
- **Nas árvores:** ver [tamanho da árvore e a regra de um erro-padrão](#tamanho-da-árvore-e-a-regra-de-um-erro-padrão-tree-size-one-standard-error-rule).
- **Aqui:** com blocos de pregões, o erro-padrão entre folds é grande, e a regra escolhe modelos de 1 a 6 features, que perdem até 2,6 pontos de R² no teste do WDO.

### Regularização ou encolhimento (*shrinkage*, *regularization*)
A segunda família de métodos do cap. 6: usar todas as features, mas acrescentar ao erro de ajuste uma penalidade pelo tamanho dos coeficientes, que os encolhe em direção a zero. O encolhimento aumenta um pouco o viés e reduz a variância das estimativas; compensa quando há muitas features para poucas observações ou features muito correlacionadas. O ridge e o lasso são os dois exemplos do livro; o tamanho da penalidade é o parâmetro de ajuste λ.
- **Aqui:** com 12 mil minutos e 45 features, encolher ganha pouco de mínimos quadrados na intensidade; com 2 pregões de treino, evita o colapso de mínimos quadrados, e, na direção, deixa os coeficientes perto de zero ([cap. 6](notebooks/ch06_model_selection.ipynb), seções 3, 4 e 6).

### Ridge (*ridge regression*)
Mínimos quadrados com uma penalidade na soma dos coeficientes ao quadrado (norma ℓ2): minimiza $RSS + \lambda \sum_j \beta_j^2$. Encolhe todos os coeficientes em direção a zero, sem zerar nenhum; quanto maior o λ, menos variância e mais viés. Com features correlacionadas, divide o efeito entre elas. Exige features padronizadas, porque a penalidade soma coeficientes de unidades diferentes.
- **Escala:** mínimos quadrados não dependem da unidade (passar uma feature de dólares para centavos divide o coeficiente por 100 e não muda nenhuma previsão). O ridge e o lasso dependem: em centavos, o coeficiente fica 100 vezes menor e o seu quadrado 10.000 vezes menor, a feature passa a ser quase não penalizada, e as previsões mudam.
- **Viés, variância e erros conforme λ cresce a partir de 0:** a variância cai sempre; o viés² sobe sempre; o erro de teste cai e depois sobe, em U; o erro de treino sobe sempre (com λ = 0, mínimos quadrados já dão o menor RSS de treino possível); o erro irredutível não muda.
- **Aqui:** com 12 mil minutos e 45 features, o ridge ganha pouco de mínimos quadrados na intensidade (19,3% contra 19,1% de R² no teste no WDO); na direção, praticamente zera os coeficientes. Na logística do [cap. 9](notebooks/ch09_svm.ipynb) (seção 12), a penalidade máxima leva os coeficientes à direção da diferença das médias das duas classes (correlação de 1,000), o mesmo limite do SVM com C mínimo, e a escolhida por blocos empata com o SVM no teste e ordena os minutos quase do mesmo jeito (correlação de postos de 0,9586 com as 48 features no WDO, com coeficientes de correlação 0,1091).

### Lasso (*least absolute shrinkage and selection operator*)
Mínimos quadrados com uma penalidade na soma dos valores absolutos dos coeficientes (norma ℓ1): minimiza $RSS + \lambda \sum_j |\beta_j|$. A penalidade ℓ1 zera coeficientes, então o lasso também seleciona features e dá um modelo **esparso** (*sparse*).
- **Penalidade × restrição** (*constraint formulation*): é o mesmo que minimizar o RSS sujeito a $\sum_j |\beta_j| \le s$ (no ridge, $\sum_j \beta_j^2 \le s$). Com duas features, a restrição do lasso é um losango, e a do ridge, um círculo; as curvas de nível do RSS costumam tocar o losango num vértice, onde um coeficiente é zero. É a geometria que explica os zeros.
- **Limiarização suave** (*soft thresholding*): com features não correlacionadas, o lasso subtrai uma quantia fixa de cada coeficiente de mínimos quadrados e zera os que ficariam com sinal trocado; o ridge divide todos pelo mesmo fator.
- **Ridge ou lasso?** Nenhum domina: o lasso tende a ganhar quando poucas features têm efeito, e o ridge, quando muitas têm efeitos pequenos. Com features muito correlacionadas, tende a ficar com uma e zerar as outras, e qual fica pode mudar com a amostra.
- **Aqui:** na intensidade, com λ escolhido por blocos de pregões, fica com 18 features (WDO) e 12 (WIN), lideradas por `amplitude` e `media_30`; só as de maior peso entram em todos os folds. Na direção, fica sem features.

### Parâmetro de ajuste (*tuning parameter*, λ)
O número que controla o tamanho da penalidade no ridge e no lasso: λ = 0 é mínimos quadrados; λ grande leva todos os coeficientes a zero (prever a média). É escolhido por validação cruzada.
- **Leitura do gráfico de validação:** o λ escolhido é o de menor erro de validação cruzada. Ele costuma cair perto de onde os coeficientes começam a encolher, porque antes disso o modelo é praticamente mínimos quadrados e o erro fica plano, mas isso é consequência, não o critério.

### Padrão do scikit-learn (`fit`, `predict`) e `GridSearchCV`
Os modelos do scikit-learn separam três momentos: o **construtor** recebe só os hiperparâmetros (`M = Ridge(alpha=2)`), o **`fit`** recebe os dados de treino (`M.fit(X, y)`) e o **`predict`** recebe os dados a prever, sempre explícitos (`M.predict(X)`, mesmo que sejam os do treino). O `GridSearchCV` automatiza a validação cruzada de uma grade de hiperparâmetros: `GridSearchCV(modelo, param_grid={'alpha': [...]}, cv=5).fit(X, y)` ajusta k vezes cada candidato, escolhe o de melhor score médio e, por padrão (`refit=True`), reajusta-o com todos os dados.
- **Onde fica o resultado:** `best_estimator_` (o modelo final, já ajustado), `best_params_` (os hiperparâmetros vencedores), `best_score_` (o score médio de validação dele) e `cv_results_` (a tabela de todos). O sublinhado no fim indica atributos que só existem depois do `fit`.

### Interpretação bayesiana do ridge e do lasso (*Bayesian interpretation*)
O ridge é a estimativa mais provável dos coeficientes quando, antes de ver os dados, cada um tem distribuição normal em torno de zero; o lasso, quando tem distribuição de Laplace, com pico em zero, o que explica por que ele zera coeficientes.

### Redução de dimensão (*dimension reduction*)
A terceira família de métodos do cap. 6: trocar as p features por M < p combinações lineares delas e fazer mínimos quadrados de y nessas combinações. A regressão em componentes principais (PCR) escolhe as combinações sem olhar para y; os mínimos quadrados parciais (PLS), olhando.
- **Aqui:** no [cap. 6](notebooks/ch06_model_selection.ipynb) (seção 5), a 1ª componente das 45 features, o nível de agitação, explica só 25% da variância delas, mas já prevê a intensidade quase tanto quanto as componentes escolhidas por validação cruzada.

### Regressão em componentes principais (*principal components regression*, PCR)
Resume as p features padronizadas em M combinações lineares, as **componentes principais** (*principal components*, as direções em que X mais varia; ver [PCA](#análise-de-componentes-principais-principal-component-analysis-pca), no cap. 12), e faz mínimos quadrados de y nelas. As componentes são escolhidas sem olhar para y; com M = p, é a regressão linear comum. Não seleciona features (cada componente combina todas) e supõe que as direções de maior variância de X são as que importam para y (ver [variáveis latentes](#variáveis-latentes-latent-variables-e-regressão-nas-componentes), no cap. 12).
- **Aqui:** a 1ª componente das 45 candidatas é o nível de agitação, e a 2ª, o movimento com sinal. Só com a 1ª, a PCR já tem R² no teste de 19,2% (WDO) e 14,0% (WIN) na intensidade.

### Mínimos quadrados parciais (*partial least squares*, PLS)
Como o PCR, regressa y em M combinações das features, mas escolhe cada direção pela relação com o que sobra de y, e não só pela variância de X: é a versão supervisionada.
- **Aqui:** chega ao mesmo R² no teste que a PCR com 2 a 6 componentes.

### Alta dimensão (*high-dimensional data*, p ≥ n)
Quando o número de features chega perto do número de observações, mínimos quadrados ajusta o treino perfeitamente e prevê mal; com p > n, nem tem solução única. Cp, AIC, BIC e R² ajustado deixam de funcionar, porque $\hat\sigma^2$ vai a zero. Ridge e lasso continuam funcionando, mas cada feature inútil a mais piora um pouco a previsão.
- **Aqui:** com 3 pregões (~1.700 minutos) e colunas de ruído, mínimos quadrados chega a 99,95% de R² no treino e −3.478% no teste (WDO); o lasso, com 4.045 features, deixa entrar no máximo 5 colunas de ruído ([cap. 6](notebooks/ch06_model_selection.ipynb), seção 7).

---

## Modelos não lineares (ISLP cap. 7)

### Sazonalidade intradiária (*intraday seasonality*)
O padrão típico de volume e volatilidade ao longo do pregão, que se repete de um dia para outro: agitação maior em alguns horários (abertura, divulgação de dados, abertura de outros mercados) e menor em outros.
- **Aqui:** no [cap. 7](notebooks/ch07_beyond_linearity.ipynb), o WDO é mais agitado na abertura e se acalma ao longo do dia; o WIN tem um pico entre 10h e 12h. Sozinho, o horário explica de 6% a 8% do \|retorno\| do minuto seguinte. O pico do WIN segue o [relógio de Nova York](#relógio-de-referência-e-horário-de-verão-daylight-saving-time).

### Relógio de referência e horário de verão (*daylight saving time*)
O horário do dia pode ser medido em mais de um relógio. O pregão da B3 segue o horário de Brasília, mas parte da agitação vem de eventos marcados em Nova York: a divulgação de dados econômicos americanos (8h30 de lá) e a abertura da bolsa de ações (9h30 de lá). Como os EUA têm horário de verão e o Brasil não, a diferença entre os dois relógios muda duas vezes por ano: passa de 1 para 2 horas no primeiro domingo de novembro e volta no segundo domingo de março. Com isso, um evento de Nova York anda uma hora no relógio de Brasília.
- **Armadilha:** um modelo com os dois relógios ao mesmo tempo só consegue separá-los pela mudança de horário, e a diferença entre eles vira uma dummy de período escondida. O modelo aprende o nível de agitação de cada período, não a forma do dia. Nenhum esquema de validação cruzada percebe a armadilha, porque, dentro do treino, a dummy acerta. Para comparar relógios, é preciso tirar o nível antes, por exemplo dividindo pela média do pregão.
- **Aqui:** no [cap. 7](notebooks/ch07_beyond_linearity.ipynb) (seção 9), `minuto_ny` conta os minutos desde a abertura de Nova York. O pico do WIN ficava às 10h30 de Brasília até 30/10 e passou para as 11h30 depois de 01/11 (p-valor de 0,00001 num teste de permutação por pregão); o do WDO não se desloca. Na previsão, o relógio de Nova York sozinho piora o WIN, e acrescentá-lo ao de Brasília não melhora: há horários fixos no relógio de Brasília, como a abertura às 9h e a alta das 10h.
- **Aqui (cap. 12):** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 9), a diferença entre a volatilidade da meia hora da abertura de Nova York e a da meia hora seguinte, no WIN, troca de sinal no relógio de Brasília (0,352 em outubro e −0,167 em novembro) e fica estável no de Nova York (0,352, 0,471 e 0,383 no teste). A PCA e o agrupamento dos pregões não isolam esse efeito, que mexe em 2 das 19 meias horas. Na curva inteira (seção 11), com quatro eventos de Nova York [identificados](#identificação-e-experimento-natural-identification-natural-experiment-e-placebo-placebo-test) pela mudança de horário, a abertura de lá acrescenta 35,704% à volatilidade da meia hora do WIN, e a meia hora seguinte, 23,475%; mesmo assim, o perfil fixo no relógio de Brasília prevê a forma de cada pregão quase tão bem quanto o de dois relógios (na validação do WIN, o de dois relógios erra 0,0016 a menos que o erro de 0,0789 do de Brasília, com erro-padrão de 0,0011).

### Sazonalidade multiplicativa e fator de sazonalidade (*multiplicative seasonality*, *intraday periodicity*)
Tratar o padrão do dia como um fator que **multiplica** o nível de volatilidade, em vez de se somar a ele: volatilidade do minuto = nível do dia × fator do horário, com o fator de média 1 (Andersen e Bollerslev, 1997). Na prática, estima-se o fator com a volatilidade de cada minuto relativa à do seu dia; divide-se a série por ele (**dessazonalização**, *deseasonalization*); modela-se a série dessazonalizada (por exemplo, com um HAR); e multiplica-se a previsão pelo fator dos minutos seguintes. Curvas desse tipo, de volume e de volatilidade ao longo do dia, também são usadas para distribuir ordens grandes ao longo do pregão.
- **Aqui:** no [cap. 7](notebooks/ch07_beyond_linearity.ipynb) (seção 10), o HAR da amplitude multiplicativo não supera a versão somada no 1 minuto; em 30 minutos, no WIN, chega a 48,3% de R² no teste, +2,5 pontos sobre a versão somada (1,5 erro-padrão).

### Linear nos coeficientes (*linear in the parameters*) e funções de base (*basis functions*)
Um modelo pode ser não linear nas variáveis e continuar sendo ajustado por mínimos quadrados, desde que seja **linear nos coeficientes**: $y = \beta_0 + \beta_1 b_1(X) + \dots + \beta_K b_K(X) + \varepsilon$, em que as $b_k$ são **funções de base** fixas, escolhidas antes (potências de X, faixas de X, bases de spline). É a ideia comum aos métodos do cap. 7: polinômios, funções degrau e splines são escolhas diferentes de base, e o ajuste continua sendo de mínimos quadrados, com toda a inferência da regressão linear. Termos polinomiais, funções degrau, splines e interações capturam efeitos não lineares desse jeito; uma combinação linear qualquer das variáveis, não, porque continua linear.

### Regressão polinomial (*polynomial regression*)
Acrescenta $X^2, X^3, \dots, X^d$ como features. Na prática, usam-se **polinômios ortogonais** (*orthogonal polynomials*), combinações das potências que não se correlacionam entre si e dão o mesmo ajuste com contas mais estáveis. O grau d mede a complexidade e é escolhido por validação cruzada; graus acima de 3 ou 4 tendem a oscilar demais, sobretudo nas pontas de X, onde há poucos dados. No exemplo do livro (consumo × potência, base Auto), o erro cai muito do grau 1 para o 2 e quase não muda depois.
- **Aqui:** no WIN, o polinômio de grau 8 da amplitude, escolhido pelo walk-forward, tem R² de −449,9% no teste ([cap. 7](notebooks/ch07_beyond_linearity.ipynb), seção 3).

### Bandas de confiança pontuais (*pointwise confidence bands*)
Para cada valor $x_0$, o intervalo de 95% da curva ajustada: $\hat f(x_0) \pm 1{,}96\,\sqrt{\ell_0^\top \hat C \ell_0}$, com $\ell_0$ a base avaliada em $x_0$ e $\hat C$ a covariância dos coeficientes. "Pontuais" porque cada ponto tem a sua banda; não é uma faixa que contenha a curva inteira com 95%.
- **Aqui:** na curva do horário, a banda por bootstrap de pregões é 3,9 vezes mais larga que a da fórmula clássica, e a HAC, 1,4 (WDO) e 1,5 (WIN) vez.

### Funções degrau (*step functions*)
Cortam X em faixas nos pontos $c_1 < \dots < c_K$ e ajustam uma constante em cada faixa: na prática, dummies de faixa. Não impõem uma forma global, mas dão saltos nos cortes (dois valores de X quase iguais podem receber previsões bem diferentes), ignoram a tendência dentro de cada faixa, e os cortes precisam ser escolhidos.
- **Aqui:** as faixas de horário do cap. 3 são funções degrau; no cap. 7, dão quase o mesmo R² que polinômios e splines.

### Polinômios por partes, nós e splines (*piecewise polynomials*, *knots*, *splines*)
Um **polinômio por partes** ajusta um polinômio diferente em cada região de X, separadas por **nós** (*knots*); sem restrições, a curva quebra nos nós. Uma **spline** é um polinômio por partes com a restrição de que as partes se emendem suavemente nos nós. Toda spline é uma função definida por partes; a função degrau é o caso de grau zero sem a continuidade. Os nós costumam ir em quantis de X, e o número deles é escolhido por validação cruzada.

### Base de uma spline linear e base truncada (*truncated power basis*)
A spline linear com um nó em t é um par de retas que se encontram em t sem salto. Uma base é $1,\ x,\ (x - t)_+$, em que $(x - t)_+ = (x - t)\cdot 1\{x > t\}$ é uma "rampa" que liga em t e permite mudar a inclinação. Bases equivalentes geram o mesmo espaço: $1,\ x,\ (x - t)\cdot 1\{x \le t\}$ (a rampa do outro lado) ou $1,\ (x - t)\cdot 1\{x \le t\},\ (x - t)\cdot 1\{x > t\}$, porque as duas rampas somam $x - t$. Indicadoras como $1\{x > t\}$ não servem: geram saltos em t.
- **Na spline cúbica** (7.4.3), a base truncada é $x, x^2, x^3$ e uma função $(x - \xi_k)^3_+$ por nó. Os pacotes usam a base **B-spline**, que gera as mesmas curvas com contas mais estáveis (ver [número de condição](#número-de-condição-condition-number)).
- **Aqui:** no [cap. 7](notebooks/ch07_beyond_linearity.ipynb) (seção 3), a base truncada cúbica com os nós da B-spline do ISLP dá as mesmas previsões no horário (diferença de no máximo 10⁻⁸ bp), mas com número de condição de até 1,2 × 10⁹, contra no máximo 40 da B-spline.

### Spline cúbica (*cubic spline*, *regression spline*)
Polinômio cúbico por partes com a função e suas 1ª e 2ª derivadas contínuas nos nós. Com K nós, tem K + 4 graus de liberdade (uma spline de grau d tem K + d + 1). Flexível no meio, mas pode oscilar nas pontas.

### Spline natural (*natural spline*)
Spline cúbica restrita a ser linear antes do primeiro nó e depois do último. Gasta menos coeficientes nas pontas e reduz a variância ali, onde há poucos dados.
- **Aqui:** na amplitude, a spline natural fica entre 12,1% e 12,7% de R² no teste em todos os esquemas, enquanto o polinômio dispara ([cap. 7](notebooks/ch07_beyond_linearity.ipynb), seção 3).

### Spline suavizada e graus de liberdade efetivos (*smoothing spline*, *effective degrees of freedom*)
A função que minimiza $\sum_i (y_i - g(x_i))^2 + \lambda \int g''(t)^2 dt$: o ajuste aos dados menos uma cobrança pela curvatura. A solução é uma spline natural com nós em todos os valores de x, encolhida pela penalidade. A flexibilidade se mede pelos **graus de liberdade efetivos**, o traço da matriz que leva y às previsões: 2 é a reta (λ = ∞), n é interpolar os dados (λ = 0).
- **Por que graus de liberdade, e não λ:** o número λ não tem escala própria. Na versão exata, depende da unidade de x; no `pygam`, que penaliza as diferenças entre coeficientes vizinhos da base, não depende das unidades, mas depende do número de observações e do número de funções de base.
- **Aqui:** na amplitude, a validação cruzada por blocos escolhe a própria reta (λ = ∞), e o GCV, λ de 0,0010 (WDO) e 0,0036 (WIN), com 17 e 16 graus de liberdade ([cap. 7](notebooks/ch07_beyond_linearity.ipynb), seção 4).

### Validação cruzada generalizada (*generalized cross-validation*, GCV)
Uma aproximação do LOOCV calculada no próprio ajuste, a partir dos resíduos e dos graus de liberdade efetivos, sem reajustar o modelo. É o atalho usual para escolher o λ de splines suavizadas e GAMs. Na spline suavizada, o próprio LOOCV tem fórmula fechada, $\sum_i [(y_i - \hat g(x_i))/(1 - S_{ii})]^2$, com $S$ a matriz que leva y às previsões; a GCV troca cada $S_{ii}$ pela média deles. As duas supõem observações independentes.
- **Aqui:** o GCV escolhe curvas flexíveis demais: 16 a 17 graus de liberdade na spline suavizada, com metade do R² no teste, e o menor λ da grade no GAM, com previsões negativas para um \|retorno\| ([cap. 7](notebooks/ch07_beyond_linearity.ipynb), seções 4 e 6).

### Regressão local (*local regression*, loess)
Estima a curva em cada ponto $x_0$ com uma regressão ponderada só nos vizinhos: a fração s dos pontos mais próximos (o **span**), com pesos que caem com a distância. Span pequeno, curva flexível; span grande, curva quase global. Com muitas features, os vizinhos ficam longe (a maldição da dimensionalidade do cap. 2); o livro sugere usá-la com no máximo 3 ou 4.
- **Aqui:** na amplitude, a validação cruzada escolhe o maior span testado (80% dos minutos).

### Modelo aditivo generalizado (*generalized additive model*, GAM) e *backfitting*
Soma funções não lineares de cada variável: $y = \beta_0 + f_1(X_1) + \dots + f_p(X_p) + \varepsilon$. Cada $f_j$ é um **efeito parcial** (*partial effect*), lido mantendo as outras variáveis fixas, e pode ser uma spline, um polinômio ou uma função degrau; com bases fixas (splines naturais, por exemplo), o GAM é uma regressão linear grande. Mantém a interpretação de "efeito de cada variável", mas não captura interações, a menos que elas sejam incluídas. O **GAM logístico** faz o mesmo com o log da chance.
- **Backfitting:** com splines suavizadas, o livro ajusta cada $f_j$ nos resíduos das outras, em ciclos, até estabilizar; converge para o ajuste conjunto, mais devagar quando as variáveis são muito correlacionadas.
- **Uma passada só não basta:** ajustar $f_1$, depois $f_2$ nos resíduos e somar não dá, em geral, o ajuste conjunto, **mesmo que X₁ e X₂ não sejam correlacionados**. Seria preciso que as colunas das bases fossem ortogonais na amostra, e correlação zero não garante isso: correlação mede só relação linear (com X₁ simétrica em torno de zero, X₂ = X₁² tem correlação zero com X₁, mas a base de X₁ reproduz X₂), e numa amostra finita a correlação nunca é exatamente zero.
- **Aqui:** com a amplitude e o horário, o GAM não passa o HAR da amplitude linear no 1 minuto; no WIN, o horário curvo ganha cada vez mais com o horizonte (+6,9 pontos de R² em 30 minutos). No GAM logístico, as curvas melhoram o log-loss, não a AUC. Uma passada só de backfitting dá R² no treino de 18,3% contra 22,4% do ajuste conjunto no WDO; com 200 ciclos, a diferença some.

### Modelo de coeficiente variável (*varying coefficient model*)
Um modelo em que o coeficiente de uma feature muda suavemente com outra variável, como o horário: $y = \beta_0(t) + \beta_1(t)\,x_1 + \dots + \varepsilon$, com cada $\beta_j(t)$ uma spline em t. É local na variável t e global nas outras (7.6), e é uma forma de pôr interações num GAM (7.7.1). Ajusta-se por mínimos quadrados, multiplicando cada feature pelas colunas da base de t. A sazonalidade multiplicativa é um caso particular, em que todos os coeficientes mudam na mesma proporção.
- **Aqui:** no [cap. 7](notebooks/ch07_beyond_linearity.ipynb) (seção 6), deixar os pesos do HAR da amplitude variarem com o horário não melhora a previsão: a validação por blocos prefere a versão somada, e, no teste, a diferença fica em no máximo 0,8 erro-padrão.

## Métodos baseados em árvores (ISLP cap. 8)

### Árvore de decisão (*decision tree*): regiões, nós e folhas (*internal nodes*, *terminal nodes*, *leaves*)
Um modelo que divide o espaço das features em retângulos que não se sobrepõem, $R_1, \dots, R_J$, e prevê, para cada x, a média de y no retângulo em que ele cai (na regressão) ou a classe mais comum ali (na classificação). As divisões se desenham como uma árvore de cabeça para baixo: cada **nó interno** é uma pergunta do tipo "$x_j < s$?", os **galhos** ligam os nós, e as **folhas** (nós terminais) são as regiões, com a previsão de cada uma. Na regressão, as regiões são escolhidas para minimizar o RSS, $\sum_j \sum_{i \in R_j} (y_i - \hat y_{R_j})^2$, por [divisão binária recursiva](#algoritmo-guloso-greedy-algorithm); a árvore para de crescer quando as folhas ficam pequenas demais (um número mínimo de observações por folha).
- **No scikit-learn:** `DecisionTreeRegressor` e `DecisionTreeClassifier`; `min_samples_leaf` é o mínimo de observações por folha, `max_leaf_nodes` limita o número de folhas, e `plot_tree` e `export_text` desenham a árvore.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 1), uma árvore com 6 folhas divide primeiro pelas médias recentes da amplitude e tem R² no teste de 17,3% (WDO) e 13,0% (WIN), abaixo do HAR da amplitude linear (19,4% e 16,4%).

### Algoritmo guloso (*greedy algorithm*)
Um algoritmo que, a cada passo, faz a melhor escolha daquele momento, sem olhar para a frente e sem voltar atrás. É rápido, mas não garante o melhor resultado global: pode parar num ótimo local. As árvores crescem assim, por **divisão binária recursiva** (*recursive binary splitting*): em cada nó, testam-se todos os preditores e pontos de corte e fica-se com a divisão que mais reduz o RSS (ou o índice de Gini, na classificação) ali, sem considerar que uma divisão pior agora poderia abrir caminho para divisões melhores depois. Testar todas as árvores possíveis seria inviável.
- **Consequência:** uma divisão que parece inútil pode ser seguida de outra muito boa. Se y depende de x₁ e x₂ em tabuleiro (positivo quando os dois têm o mesmo sinal), nenhuma divisão isolada em x₁ ou em x₂ reduz o erro, mas as duas juntas separam as classes perfeitamente. Por isso o livro não para de dividir quando o ganho fica pequeno: cresce uma árvore grande e depois a poda.
- **Outros gulosos:** a [seleção passo a passo para a frente](#seleção-passo-a-passo-stepwise-selection-para-a-frente-e-para-trás-forward-backward), que acrescenta a feature que mais ajuda agora e nunca a tira, ao contrário da [seleção do melhor subconjunto](#seleção-do-melhor-subconjunto-best-subset-selection), que testa todas as combinações; e o [boosting](#boosting), que escolhe cada árvore dado o que já existe, sem rever as anteriores (o artigo do boosting por gradiente se chama *Greedy function approximation*, Friedman, 2001). O [BART](#bart-bayesian-additive-regression-trees) perturba e pode desfazer mudanças, o que o ajuda a sair de ótimos locais.

### Poda por complexidade de custo (*cost complexity pruning*, *weakest link pruning*)
Uma árvore grande se ajusta demais ao treino; uma pequena demais perde estrutura. O livro cresce uma árvore grande, $T_0$, e depois a poda: para cada α ≥ 0, escolhe a subárvore T de $T_0$ que minimiza
$$\sum_{m=1}^{|T|} \sum_{i \in R_m} (y_i - \hat y_{R_m})^2 + \alpha |T|,$$
em que |T| é o número de folhas. É a mesma ideia do [lasso](#lasso-least-absolute-shrinkage-and-selection-operator): o erro de ajuste mais uma cobrança pelo tamanho. Com α = 0, fica a árvore inteira; conforme α cresce, as subárvores encolhem até a raiz. Elas formam uma sequência encaixada, obtida podando, a cada passo, o **elo mais fraco**: o nó interno cuja remoção menos aumenta o RSS por folha retirada. O α se escolhe por validação cruzada e, no fim, poda-se a árvore do conjunto inteiro com ele (algoritmo 8.1 do livro).
- **No scikit-learn:** `ccp_alpha` e `cost_complexity_pruning_path`. O α do scikit-learn é o do livro dividido pelo número de observações, porque o custo de cada folha é a impureza média vezes a fração das observações que caem nela.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 1), a árvore de 489 folhas do WDO, sem poda, tem R² de 1,9% no teste; podada por validação cruzada, fica com 11 folhas e 17,0%. No WIN, os blocos de pregões escolhem 2 folhas (6,6%), e os minutos sorteados, 12 (13,6%).

### Tamanho da árvore e a regra de um erro-padrão (*tree size*, *one-standard-error rule*)
Na poda, a validação cruzada dá um erro para cada tamanho de árvore (número de folhas). Em vez de ficar com o tamanho de menor erro, a [regra de um erro-padrão](#regra-de-um-erro-padrão-one-standard-error-rule) fica com a menor árvore cujo erro está a até um erro-padrão do mínimo. Diferenças menores que isso são ruído da validação cruzada, e, entre árvores indistinguíveis, a menor é mais fácil de ler e varia menos de uma amostra para outra.
- **Passo a passo:** (1) achar o tamanho com menor erro de validação cruzada; (2) somar a esse erro o seu erro-padrão, que é o topo da barra de erro; (3) escolher o menor tamanho cujo erro fica abaixo dessa linha.
- **Exemplo do beisebol (Hitters, slides da aula):** o mínimo da validação cruzada está em 3 folhas (≈ 0,41), com a barra indo até ≈ 0,49. Com 2 folhas, o erro é ≈ 0,48, dentro da faixa, então a regra escolhe 2; com 1 folha (≈ 0,74), fica muito acima. O livro não aplica a regra nesse exemplo, só aponta o mínimo em 3.
- **No scikit-learn:** o tamanho da árvore se controla por `max_leaf_nodes` ou pela poda por complexidade de custo, `ccp_alpha`; `cost_complexity_pruning_path` dá os valores de `ccp_alpha` a testar na validação cruzada.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 1), a regra escolhe a mesma árvore do mínimo em todos os casos: as árvores menores ficam mais de um erro-padrão abaixo.

### Árvore de classificação (*classification tree*): índice de Gini, entropia e taxa de erro (*Gini index*, *entropy*, *classification error rate*)
Como a árvore de regressão, mas cada folha prevê a classe mais comum entre as suas observações, e as frações de cada classe na folha servem de probabilidades. No lugar do RSS, três medidas de quão misturada está uma folha m, com $\hat p_{mk}$ a fração da classe k nela:
- **Taxa de erro:** $E = 1 - \max_k \hat p_{mk}$, a fração das observações que não são da classe mais comum.
- **Índice de Gini:** $G = \sum_k \hat p_{mk}(1 - \hat p_{mk})$, pequeno quando a folha é quase toda de uma classe (folha **pura**).
- **Entropia:** $D = -\sum_k \hat p_{mk} \log \hat p_{mk}$, com o mesmo comportamento do Gini e valores parecidos.

Para crescer a árvore, o livro usa o Gini ou a entropia, mais sensíveis à pureza: uma divisão pode deixar as duas folhas prevendo a mesma classe, sem mudar a taxa de erro, e ainda assim valer a pena, porque uma delas fica mais pura e a previsão ali, mais segura. Para podar, qualquer uma das três serve, e a taxa de erro é a preferida quando o objetivo é acertar a classe. No scikit-learn, `criterion="gini"` ou `"entropy"`.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 2), com o erro de classificação como critério de poda e blocos de pregões, sobra só a raiz no minuto extremo em três de quatro casos: com 5% de minutos extremos, quase nenhuma folha passa de 50%. Com o log-loss, as árvores têm de 5 a 12 folhas, e Gini e entropia dão resultados parecidos no teste.

### Árvores × modelos lineares (*trees versus linear models*): vantagens e desvantagens
A regressão linear supõe $f(X) = \beta_0 + \sum_j \beta_j X_j$; a árvore, $f(X) = \sum_m c_m \cdot 1(X \in R_m)$, uma função em degraus. Se a relação verdadeira é perto de linear, o modelo linear ganha, porque a árvore precisa de muitos degraus para imitar uma reta; se ela é muito não linear, com interações e limiares, a árvore pode ganhar. A escolha se faz pelo erro de teste ou de validação cruzada (seção 8.1.3).
- **Vantagens das árvores:** são fáceis de explicar, até mais que a regressão linear; lembram o jeito como as pessoas decidem; podem ser desenhadas; e usam features qualitativas sem dummies.
- **Desvantagens:** costumam prever pior que outros métodos e não são robustas: uma pequena mudança nos dados pode mudar muito a árvore. Juntar muitas árvores ([bagging](#bagging-bootstrap-aggregation), [random forest](#random-forest-floresta-aleatória), [boosting](#boosting)) melhora muito a previsão, à custa da leitura.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 3), com só a amplitude, cuja relação com o \|retorno\| seguinte é quase linear, a árvore perde para a reta: 11,7% contra 12,1% no teste do WDO e 11,3% contra 12,2% no WIN.

### Bagging (*bootstrap aggregation*)
Uma árvore crescida até o fim tem viés baixo e variância alta: duas metades dos mesmos dados podem dar árvores bem diferentes. O bagging sorteia B amostras [bootstrap](#bootstrap), cresce uma árvore profunda, sem poda, em cada uma e combina as B previsões: a média, na regressão; o voto da maioria ou a média das probabilidades, na classificação. Tirar a média de várias estimativas ruidosas reduz a variância sem mexer muito no viés. Serve para qualquer método, mas ajuda mais nos instáveis, como as árvores.
- **B:** aumentar o número de árvores não causa [overfitting](#overfitting-sobreajuste); a partir de certo ponto, o erro só para de cair. Basta um B grande o bastante para o erro estabilizar (no livro, 100 já basta).
- **Custo:** perde-se a leitura de uma árvore só, que dava para desenhar e explicar. A [importância das variáveis](#importância-das-variáveis-variable-importance) recupera parte disso.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 4), com árvores crescidas até o fim (folhas de 1 minuto), 200 árvores ainda não bastam, e o bagging perde 3,7 pontos de R² do HAR da amplitude no WDO; com folhas de 20 minutos, empata com ele.

### Voto da maioria × média das probabilidades (*majority vote* × *average probability*; *hard* × *soft voting*)
Dois jeitos de juntar as previsões de vários classificadores numa classe só, como as árvores do [bagging](#bagging-bootstrap-aggregation), cada uma ajustada numa amostra bootstrap. No **voto da maioria**, cada modelo converte sua probabilidade em classe (corte de 0,5) e vota; vence a classe mais votada. A confiança se perde: 0,51 e 0,99 valem o mesmo voto. Na **média das probabilidades**, tira-se a média das probabilidades estimadas e só então se aplica o corte, de modo que um modelo convicto pesa mais que um indeciso.
- **Quando discordam:** com P(Vermelho | X) = 0,10, 0,15, 0,20, 0,20, 0,55, 0,60, 0,60, 0,65, 0,70 e 0,75 (ISLP cap. 8, exercício 5), 6 das 10 estimativas passam de 0,5 e o voto dá Vermelho; a média é 0,45 e dá Verde. Os seis votos a favor são tímidos, e os quatro contra, convictos.
- **Na prática:** a média devolve uma probabilidade que serve para a [curva ROC](#curva-roc-e-auc) e para escolher outro [limiar](#limiar-de-decisão-decision-threshold); no voto, a "probabilidade" é só a fração de modelos em cada classe. O `RandomForestClassifier` do scikit-learn usa a média do `predict_proba` das árvores, e não o voto da proposta original de Breiman. Com árvores crescidas até o fim, as folhas tendem a ser puras, cada árvore diz 0 ou 1 e as duas regras quase sempre coincidem.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 10), com folhas de 20 a 50 minutos, as árvores dão probabilidades longe de 0 e de 1, e o voto joga isso fora: na floresta de classificação, o log-loss com o voto fica de 2,6 a 13,5 erros-padrão acima do da logística, enquanto a média das probabilidades fica abaixo; no minuto extremo do WIN, a AUC cai de 0,8003 para 0,6614.

### Erro out-of-bag (*out-of-bag error*)
Cada árvore do bagging vê cerca de 2/3 das observações ([63,2%](#out-of-bag-e-a-fração-de-632)); o terço restante fica de fora dela. Para prever a observação i, usam-se só as árvores em que ela ficou de fora (umas B/3) e combinam-se essas previsões. Comparando com o y verdadeiro de todas as observações, sai uma estimativa do erro de teste sem separar um conjunto de validação e sem refazer o ajuste.
- **Equivale a:** com B grande, ao erro da [LOOCV](#loocv-leave-one-out-e-o-atalho-da-alavancagem), de graça. Serve para acompanhar o erro conforme B cresce e para escolher o m da random forest. No scikit-learn, `oob_score=True`.
- **Cuidado:** como o bootstrap comum, supõe observações independentes. Em séries temporais, a observação deixada de fora tem vizinhas parecidas dentro da amostra, e o erro out-of-bag sai otimista (ver [validação cruzada para séries temporais](#validação-cruzada-para-séries-temporais-time-series-cross-validation-blocos-e-embargo-blocking-embargo)).
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 4), o out-of-bag da floresta estima R² de 26,4% no WIN, contra 21,5% da validação por blocos de pregões e 16,4% no teste.

### Importância das variáveis (*variable importance*)
Um resumo de quanto cada preditor contribui num conjunto de árvores: soma-se a redução do RSS (regressão) ou do índice de Gini (classificação) em todas as divisões que usam aquele preditor e tira-se a média sobre as B árvores. Um valor alto indica um preditor muito usado e útil para dividir; não diz o sinal do efeito nem que ele seja causal. No scikit-learn, `feature_importances_`.
- **Viés:** essa medida é calculada no treino e favorece preditores contínuos ou com muitas categorias, que oferecem mais pontos de corte. A **importância por permutação** (`sklearn.inspection.permutation_importance`) embaralha uma coluna por vez em dados de validação e mede quanto o erro piora. É mais confiável, mas subestima preditores correlacionados: com um deles embaralhado, o modelo ainda conta com o parceiro.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 5), por impureza, `amp_media_5` lidera nos dois ativos. Por permutação, embaralhar o grupo de intensidade custa 17,5 (WDO) e 20,0 (WIN) pontos de R², mas cada feature sozinha custa no máximo 1,2 e 3,4, porque as médias se substituem.

### Correlação entre as árvores (*decorrelation*)
A variância da média de B estimativas, cada uma com variância σ² e correlação ρ entre pares, é $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$. Aumentar B elimina só o segundo termo; o primeiro fica. No bagging, se houver um preditor muito forte, quase todas as árvores o usam na primeira divisão, saem parecidas e ρ fica alto, de modo que a média reduz pouco a variância. Baixar ρ é o que a [random forest](#random-forest-floresta-aleatória) faz.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 4), com folhas de 20 minutos, o bagging fica em 19,9% (WDO) e 20,3% (WIN) de R² na validação por blocos, contra 20,4% e 21,5% da floresta com m = √p.

### Random forest (floresta aleatória)
O bagging com um sorteio a mais: a cada divisão de cada árvore, só m preditores, sorteados entre os p, podem ser usados; no nó seguinte, sorteia-se de novo. Em média, (p − m)/p das divisões nem consideram o preditor forte, o que dá chance aos outros, deixa as árvores menos parecidas e faz a média reduzir mais a variância (ver [correlação entre as árvores](#correlação-entre-as-árvores-decorrelation)). Com m = p, é o bagging.
- **Escolha de m:** o ponto de partida usual é m ≈ √p na classificação e m ≈ p/3 na regressão. Um m pequeno ajuda quando há muitos preditores correlacionados. Dá para ajustar m pelo [erro out-of-bag](#erro-out-of-bag-out-of-bag-error).
- **B:** como no bagging, aumentar B não causa overfitting.
- **No scikit-learn:** m é `max_features` e B é `n_estimators`. O padrão do `RandomForestClassifier` é `"sqrt"`; o do `RandomForestRegressor` é usar todas as colunas, ou seja, sem mexer em `max_features`, ele faz bagging.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seções 4 e 8), a floresta com m = √p ≈ 6 e folhas de 20 minutos, escolhida por blocos no WDO, ganha 0,78 ponto de R² do HAR da amplitude no teste (2,1 erros-padrão); no WIN, os blocos escolhem m = p/3 e folhas de 50, que empata com o HAR. O tamanho das folhas importa mais que m, e folhas de 100 e 200 minutos já pioram.

### Boosting
Em vez de árvores independentes, árvores em sequência: cada árvore nova é ajustada aos resíduos do modelo atual e entra na soma encolhida por λ. O algoritmo do livro, para regressão: começa com $\hat f(x) = 0$ e $r_i = y_i$; para b = 1, …, B, ajusta uma árvore $\hat f^b$ com d divisões aos dados (X, r), faz $\hat f \leftarrow \hat f + \lambda \hat f^b$ e $r_i \leftarrow r_i - \lambda \hat f^b(x_i)$; no fim, $\hat f(x) = \sum_b \lambda \hat f^b(x)$. Não usa amostras bootstrap. A ideia é aprender devagar: cada árvore, pequena, melhora o modelo onde ele ainda erra.
- **Três parâmetros:** o número de árvores B, o [encolhimento λ](#encolhimento-ou-taxa-de-aprendizado-shrinkage-learning-rate) e o [número de divisões d](#profundidade-de-interação-e-tocos-interaction-depth-stumps).
- **B causa overfitting:** ao contrário do bagging e da random forest, cada árvore nova se ajusta mais ao treino. O overfitting vem devagar, mas vem; B se escolhe por validação cruzada ou por [parada antecipada](#parada-antecipada-early-stopping).
- **Árvores pequenas bastam:** como cada árvore leva em conta as que já foram feitas, árvores de uma ou poucas divisões costumam ser suficientes.
- **Generalização:** trocar os resíduos pelo gradiente de uma perda qualquer dá o [boosting por gradiente](#boosting-por-gradiente-gradient-boosting).
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 6), a validação por blocos escolhe tocos com λ = 0,01 e 1.214 árvores no WDO (20,0% no teste) e árvores de 2 divisões com λ = 0,1 e 61 árvores no WIN (15,9%). Com λ = 0,1 e 4 divisões, o R² no teste cai a cada árvore depois das primeiras dezenas.

### Encolhimento ou taxa de aprendizado (*shrinkage*, *learning rate*)
O número λ, entre 0 e 1, que multiplica cada árvore nova antes de somá-la ao modelo; valores típicos são 0,01 ou 0,001. Quanto menor λ, mais devagar o modelo aprende e mais árvores são necessárias para chegar ao mesmo ajuste, mas o resultado costuma generalizar melhor. λ e B se escolhem juntos.
- **Nomes:** não confundir com o λ do [ridge](#ridge-ridge-regression) e do [lasso](#lasso-least-absolute-shrinkage-and-selection-operator), que é uma penalidade. No [XGBoost](#xgboost-extreme-gradient-boosting) e no scikit-learn, o encolhimento é `learning_rate` (no XGBoost, também `eta`), e o `lambda` do XGBoost é outra coisa: a penalidade nas folhas.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 6), com λ = 0,01, as curvas de R² sobem devagar e ficam planas por centenas de árvores; com λ = 0,1, sobem em poucas dezenas de árvores.

### Profundidade de interação e tocos (*interaction depth*, *stumps*)
O número d de divisões de cada árvore do boosting controla a complexidade do conjunto. Uma árvore com d divisões envolve no máximo d variáveis, então d é a ordem máxima das interações que o modelo capta. Com d = 1, cada árvore é um **toco** (uma divisão, duas folhas) que usa uma variável só, e o boosting vira um [modelo aditivo](#modelo-aditivo-generalizado-generalized-additive-model-gam-e-backfitting): uma soma de funções de cada preditor, sem interações. No livro, d = 1 costuma funcionar bem.
- **No XGBoost e no scikit-learn:** o controle é `max_depth`, a profundidade, e não o número de divisões. Uma árvore de profundidade k tem até $2^k$ folhas, e cada caminho até uma folha usa no máximo k variáveis, então ela capta interações de até k variáveis.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 6), os dois esquemas de validação escolhem tocos (d = 1) no WDO, e o boosting vira um modelo aditivo; a curva de dependência parcial do horário é plana.

### Boosting por gradiente (*gradient boosting*)
A generalização do boosting para qualquer função de perda derivável: cada árvore nova é ajustada ao gradiente negativo da perda em relação à previsão atual. Com o erro quadrático, ½(y − ŷ)², o gradiente negativo é y − ŷ, o próprio resíduo, e volta-se ao algoritmo do livro. Com a log-loss, faz-se classificação; com a perda absoluta ou a de Huber, regressão robusta a outliers; com a perda quantílica, regressão de quantis. É um gradiente descendente no espaço das funções, em que cada passo é uma árvore (Friedman, 2001).
- **No scikit-learn:** `GradientBoostingRegressor` e `GradientBoostingClassifier`, e as versões por histograma, bem mais rápidas em bases grandes, `HistGradientBoostingRegressor` e `HistGradientBoostingClassifier`.
- **Aqui:** o [cap. 8](notebooks/ch08_tree_based.ipynb) usa o `HistGradientBoostingRegressor`, bem mais rápido que o `GradientBoostingRegressor` do lab com os 12 mil minutos do treino.

### Perda gama e QLIKE (*gamma deviance*)
A perda gama compara uma previsão μ > 0 com um alvo y > 0 por $2[\log(\mu/y) + y/\mu - 1]$. Aplicada ao quadrado do alvo, $y = \sigma^2$, com μ = f a variância prevista, ela vale $2(\log f + \sigma^2/f) - 2\log\sigma^2 - 2$: a [QLIKE](#qlike-e-funções-de-perda-robustas-robust-loss-functions) mais termos que só dependem do alvo. Minimizar uma é minimizar a outra, então um boosting com `loss="gamma"` no quadrado da volatilidade é treinado para a própria QLIKE e prevê a variância direto, sem transformar o alvo. A perda exige alvo positivo, e os zeros precisam de um piso.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 12), o boosting com perda gama reduz a QLIKE do HAR da amplitude em 5 minutos nos dois ativos (3,0 e 3,6 erros-padrão). No 1 minuto do WDO, ele prevê em média 3,96 bps, perto da raiz da média do quadrado do alvo (4,48) e longe da média do \|retorno\| (3,14): a QLIKE cai muito (14 erros-padrão), e o R², que premia acertar a média, também (12,7%).

### Parada antecipada (*early stopping*)
Um jeito de escolher B no boosting num ajuste só: separa-se um conjunto de validação, acompanha-se o erro nele a cada árvore nova e para-se quando ele não melhora por um número fixo de rodadas (por exemplo, 50), ficando com o melhor B. Em séries temporais, a validação deve vir depois do treino no tempo. No XGBoost, `early_stopping_rounds`; nos `HistGradientBoosting*`, `early_stopping` e `n_iter_no_change`.
- **Cuidado:** usar o mesmo conjunto para parar e para relatar o erro final é otimista, pelo mesmo motivo do [viés na escolha de modelos](#viés-do-erro-de-validação-cruzada-na-escolha-de-modelos-optimism-maldição-do-vencedor-winners-curse); o erro final se mede num terceiro conjunto.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 6), a parada antecipada do scikit-learn, que sorteia 10% dos minutos para validar, dá o pior boosting no teste do WIN (14,7%, com 81 árvores); validando nos 5 últimos pregões do treino, 15,8%.
- **Em redes** ([cap. 10](notebooks/ch10_deep_learning.ipynb), seção 3): acompanha-se a validação a cada época (ver [regularização de redes](#regularização-de-redes-ridge-weight-decay-dropout-e-parada-antecipada)). Validando nos 5 últimos pregões do treino, a rede sem regularização para na 8ª (WDO) e na 14ª época (WIN), e o R² no teste fica no nível das redes regularizadas.

### Gráfico de dependência parcial (*partial dependence plot*)
Mostra o efeito de uma feature $x_j$ num modelo qualquer, descontando as outras pela média: para cada valor v, troca-se $x_j$ por v em todas as observações e tira-se a média das previsões, $\bar f_j(v) = \frac{1}{n} \sum_i \hat f(v, x_{i,-j})$. Num modelo aditivo, como um GAM ou um boosting de tocos, é exatamente o efeito daquela feature; com interações, é uma média delas. Com features correlacionadas, a média passa por combinações que quase não existem nos dados (uma amplitude enorme com médias recentes baixas, por exemplo), e a curva deve ser lida com cuidado. O livro mostra esses gráficos para o boosting (seção 8.2.3 e lab).
- **No scikit-learn:** `sklearn.inspection.partial_dependence` e `PartialDependenceDisplay`.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 6), as curvas do boosting nas médias da amplitude são degraus que seguem a reta do HAR, mais achatados, e a do horário é plana no WDO.

### XGBoost (*eXtreme Gradient Boosting*)
Uma implementação do [boosting por gradiente](#boosting-por-gradiente-gradient-boosting) (Chen e Guestrin, 2016) que virou padrão para dados tabulares. O que a distingue:
- **Regularização no objetivo:** cada árvore minimiza a perda mais $\gamma T + \frac{1}{2}\lambda \sum_j w_j^2$, em que T é o número de folhas e $w_j$ é o valor de cada folha. Com erro quadrático, cada folha prevê $w_j = \frac{\sum_{i \in j} r_i}{n_j + \lambda}$, a média dos resíduos da folha encolhida para zero, como no ridge; com λ = 0, volta-se ao boosting do livro. `reg_alpha` acrescenta uma penalidade L1, como no lasso.
- **Segunda ordem:** usa a primeira e a segunda derivada da perda (um passo de Newton), o que dá o valor de cada folha e o ganho de cada divisão numa fórmula fechada, para qualquer perda com segunda derivada.
- **Poda pelo ganho:** uma divisão só fica se reduzir o objetivo em mais que γ (`gamma`); a árvore cresce até `max_depth` e é podada de volta.
- **Sorteios:** `subsample` usa uma fração das linhas em cada árvore, e `colsample_bytree`, uma fração das colunas, o truque do m da [random forest](#random-forest-floresta-aleatória).
- **Engenharia:** busca de divisões por histogramas e quantis, em paralelo, e tratamento nativo de valores faltantes: cada divisão aprende para que lado mandá-los.
- **Nomes:** B é `n_estimators`; o encolhimento λ do livro é `learning_rate` ou `eta` (padrão 0,3); `reg_lambda` ou `lambda` (padrão 1) é a penalidade nas folhas. LightGBM e CatBoost seguem a mesma linha, com variações de engenharia.

### BART (*Bayesian additive regression trees*)
Uma soma de K árvores, como no boosting, ajustada de outro jeito. Começa com as K árvores de um nó só, cada uma prevendo $\bar y / K$. A cada iteração b = 2, …, B, percorre as árvores uma a uma: calcula o resíduo parcial da árvore k, $r_i = y_i - \sum_{k' \ne k} \hat f_{k'}(x_i)$ (o y menos as outras K − 1 árvores, na versão mais recente de cada uma), e, em vez de ajustar uma árvore nova a ele, **perturba** a árvore k da iteração anterior: acrescenta ou poda galhos, ou muda os valores das folhas, num sorteio que favorece as mudanças que melhoram o ajuste. A previsão final é a média das somas $\hat f^b(x)$ depois das L primeiras iterações, o [burn-in](#mcmc-e-burn-in-markov-chain-monte-carlo): $\hat f(x) = \frac{1}{B-L}\sum_{b=L+1}^{B} \hat f^b(x)$.
- **Por que funciona:** perturbar a árvore anterior, em vez de ajustá-la do zero, limita o quanto cada passo se adapta aos dados, o que protege contra overfitting; as árvores ficam pequenas. Percorrer as árvores com resíduos parciais lembra o [backfitting](#modelo-aditivo-generalizado-generalized-additive-model-gam-e-backfitting) do GAM, com sorteio.
- **Bayesiano:** cada perturbação é um sorteio da distribuição a posteriori das árvores, e o algoritmo é um [MCMC](#mcmc-e-burn-in-markov-chain-monte-carlo). Por isso, além da média, as B − L somas dão percentis de $\hat f(x)$, uma medida da incerteza da previsão.
- **Na prática:** funciona bem quase sem ajuste; no livro, K = 200, B = 1.000 e L = 100. Conforme as iterações avançam, o erro de teste do BART se estabiliza, enquanto o do boosting acaba voltando a subir. No pacote do livro, `ISLP.bart.BART`.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 7), com 50 árvores e 40 iterações, sem escolha por validação, o BART chega a 20,0% (WDO) e 16,0% (WIN) de R² no teste, no nível da floresta e do boosting. A faixa de 90% das iterações tem, em média, 1,42 bp (WDO) e 2,30 bps (WIN), menos que o erro absoluto médio de cada minuto (2,04 e 2,45 bps), e cresce junto com a previsão.

### MCMC e burn-in (*Markov chain Monte Carlo*)
Um jeito de sortear de uma distribuição complicada demais para escrever em fórmula, como a posteriori das árvores do BART: monta-se uma cadeia em que cada sorteio depende só do anterior (uma cadeia de Markov) e que, depois de rodar o bastante, passa a produzir sorteios da distribuição desejada. Os primeiros sorteios ainda carregam o ponto de partida e são descartados: é o **burn-in** (aquecimento), as L primeiras iterações do BART. Sorteios seguidos são correlacionados, então mil deles informam menos que mil sorteios independentes de uma [simulação de Monte Carlo](#simulação-de-monte-carlo-monte-carlo-simulation) comum.

### Bagging × random forest × boosting × BART
O resumo do livro (seção 8.2.5):
- **Bagging:** árvores independentes, cada uma numa amostra bootstrap; tendem a sair parecidas e podem ficar presas em ótimos locais.
- **Random forest:** árvores independentes, em amostras bootstrap, descorrelacionadas pelo sorteio de m preditores a cada divisão.
- **Boosting:** só os dados originais, sem bootstrap; árvores em sequência, cada uma nos resíduos das anteriores, aprendendo devagar.
- **BART:** só os dados originais; árvores em sequência, cada uma perturbada a partir da versão anterior, o que explora melhor o espaço de modelos e evita ficar preso num ótimo local.
- **Em comum:** por serem feitos de árvores, não precisam de [padronização](#padronização-standardization) (trocar x por uma transformação crescente dele, como o log, não muda as divisões possíveis), captam interações e não linearidades sem que seja preciso especificá-las e ganham em previsão o que perdem em interpretação.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 8), com folhas grandes, os quatro conjuntos ficam a menos de 1 ponto de R² do HAR da amplitude linear no teste; dia a dia, a floresta e o boosting não ganham dele de forma clara.

### Curva de aprendizado (*learning curve*)
O desempenho fora da amostra conforme o tamanho do treino. Um modelo flexível, com muitos parâmetros ou muitas features, tem variância alta com poucos dados e melhora mais conforme a amostra cresce; um modelo simples chega logo ao seu limite e depois quase não muda. O ponto em que as curvas se cruzam diz de quantos dados o modelo flexível precisa para compensar. Em séries temporais, o treino é a janela dos períodos imediatamente anteriores, e uma janela maior também traz regimes mais antigos: a curva mistura mais dados com dados menos parecidos com o presente.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 13), de 5 para 22 pregões de treino, a vantagem da floresta sobre o HAR da amplitude vai de −0,95 a 0,00 ponto de R² no WIN e de −0,29 a +0,50 no WDO: as árvores melhoram com mais dados, mas ainda não passam o HAR com folga.

### Árvores nos resíduos de um modelo linear (*residual fitting*; modelo híbrido)
Ajustar primeiro um modelo linear e depois árvores (uma floresta ou um boosting) nos resíduos dele; a previsão é a soma das duas partes. A reta fica com o modelo linear, que a descreve com poucos parâmetros, e as árvores ficam com o que sobra (limiares, curvas e interações), que elas captam sem especificação. Começar o boosting pela previsão do modelo linear é a mesma ideia. Na validação cruzada, o modelo linear é refeito em cada fold, para não vazar informação.
- **Aqui:** no [cap. 8](notebooks/ch08_tree_based.ipynb) (seção 14), a floresta nos resíduos do HAR da amplitude ganha dele em 9 de 10 pregões no 1 minuto do WDO (5,4 erros-padrão) e em todos os 10 nos horizontes do WIN (+7,4 pontos de R² em 30 minutos), onde empata com o horário curvo do cap. 7.

---

## Máquinas de vetores de suporte (ISLP cap. 9)

### Hiperplano (*hyperplane*) e hiperplano separador (*separating hyperplane*)
Em p dimensões, um hiperplano é o conjunto dos pontos x com $\beta_0 + \beta_1 x_1 + \dots + \beta_p x_p = 0$: uma reta em duas dimensões, um plano em três. Ele divide o espaço em dois lados, conforme o sinal de $f(x) = \beta_0 + \beta^T x$. Um **hiperplano separador** deixa todas as observações de uma classe de um lado e todas as da outra do outro lado; com as classes codificadas como $y_i \in \{-1, 1\}$, isso é $y_i f(x_i) > 0$ para todo i. Classifica-se pelo sinal de f(x), e |f(x)| diz quão longe da fronteira o ponto está: quanto mais longe, mais segura a classificação.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 1), com a média da amplitude dos últimos 5 minutos e o horário, nenhum hiperplano separa os minutos agitados dos calmos: o melhor erra de 37,6% a 37,9% do treino no WDO.

### Classificador de margem máxima (*maximal margin classifier*) e margem (*margin*)
Se existe um hiperplano separador, existem infinitos: basta girá-lo ou deslocá-lo um pouco. O classificador de margem máxima fica com o que está mais longe das observações. A **margem** M é a menor distância entre as observações de treino e o hiperplano, e o problema é

$$\max_{\beta_0, \beta} M \quad \text{sujeito a} \quad \|\beta\| = 1, \quad y_i(\beta_0 + \beta^T x_i) \ge M \text{ para todo } i.$$

Sem a restrição ‖β‖ = 1, o problema equivale a minimizar ‖β‖ com $y_i f(x_i) \ge 1$, e a faixa entre as duas margens tem largura 2/‖β‖. Quando as classes não podem ser separadas, o problema não tem solução: é preciso a [margem suave](#classificador-de-vetores-de-suporte-support-vector-classifier-margem-suave-soft-margin-e-o-c).
- **Por que a margem:** um hiperplano colado em alguma observação classifica bem o treino, mas qualquer ponto novo um pouco deslocado cai do lado errado. A margem larga é uma aposta de que os pontos novos se parecem com os do treino.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 1), como as classes não são separáveis, só a margem suave tem solução. Com o C do scikit-learn indo de 0,001 a 0,1, a faixa do WDO encolhe de 2,71 para 2,21 desvios-padrão.

### Vetores de suporte (*support vectors*)
As observações que ficam sobre a margem, dentro dela ou do lado errado do hiperplano. Só elas determinam a fronteira: mover qualquer outra observação, sem que ela entre na margem, não muda nada. Por isso o SVM é pouco sensível aos pontos longe da fronteira, ao contrário da [LDA](#análise-discriminante-linear-linear-discriminant-analysis-lda), que usa as médias de todas as observações, e parecido com a [regressão logística](#regressão-logística-logistic-regression), em que os pontos longe da fronteira pesam pouco.
- **No scikit-learn:** `SVC().support_` dá os índices dos vetores de suporte, e `n_support_`, quantos há em cada classe. No `LinearSVC`, eles não ficam guardados, mas são os pontos com $y_i f(x_i) \le 1$.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seções 1 e 2), de 78,3% a 100% dos minutos do treino são vetores de suporte: com classes tão misturadas, quase todo minuto fica dentro da margem.

### Classificador de vetores de suporte (*support vector classifier*), margem suave (*soft margin*) e o C
Permite que algumas observações fiquem dentro da margem ou do lado errado do hiperplano:

$$\max_{\beta_0, \beta, \varepsilon} M \quad \text{sujeito a} \quad \|\beta\| = 1, \quad y_i f(x_i) \ge M(1 - \varepsilon_i), \quad \varepsilon_i \ge 0, \quad \sum_i \varepsilon_i \le C.$$

As **folgas** (*slack variables*) $\varepsilon_i$ dizem onde cada observação está: $\varepsilon_i = 0$, do lado certo da margem; entre 0 e 1, dentro da margem, mas do lado certo do hiperplano; acima de 1, do lado errado. O C do livro é um **orçamento** para as violações: com C = 0, volta-se à margem máxima; com C maior, a margem alarga, mais pontos viram vetores de suporte, e o classificador tem mais viés e menos variância. Como uma observação do lado errado tem $\varepsilon_i > 1$, no máximo C observações ficam do lado errado.
- **No scikit-learn, o C é ao contrário:** `SVC(C=...)` e `LinearSVC(C=...)` minimizam $\tfrac12\|\beta\|^2 + C\sum_i \xi_i$, e o C multiplica as violações. C pequeno é margem larga, com muitos vetores de suporte (o C grande do livro); C grande é margem estreita. O lab do ISLP usa a convenção do scikit-learn.
- **Implementações:** `SVC(kernel="linear")` resolve o problema exato (libsvm) e fica lento com dezenas de milhares de observações; `LinearSVC(loss="hinge")` (liblinear) é muito mais rápido e resolve quase o mesmo problema: a diferença é que também penaliza o intercepto, o que pesa quando C é muito pequeno. Em qualquer caso, padronizar as features antes (`StandardScaler`), porque a margem é uma distância e depende da escala.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 2), o SVM linear empata com a logística no minuto agitado (erro no teste de 37,06% contra 37,67% no WDO; AUC de 0,6755 contra 0,6773). Com as 48 features, a validação por blocos escolhe o menor C da grade, 0,00001. Com C tão pequeno, todos ou quase todos os minutos ficam dentro da margem, e os coeficientes ficam proporcionais à diferença entre as médias das features nas duas classes (correlação de 0,99): o SVM vira uma LDA que ignora as correlações entre as features, o [classificador do centroide mais próximo](#classificador-do-centroide-mais-próximo-nearest-centroid-classifier-e-lda-diagonal-diagonal-lda).

### Kernel e truque do kernel (*kernel*, *kernel trick*)
A solução do classificador de vetores de suporte depende das observações só pelos produtos internos entre elas: $f(x) = \beta_0 + \sum_{i \in S} \alpha_i \langle x, x_i \rangle$, com $\alpha_i \ne 0$ só nos vetores de suporte S. Trocar o produto interno por uma função $K(x_i, x_{i'})$, um **kernel**, equivale a ajustar uma fronteira linear num espaço de features ampliado, sem precisar calcular esse espaço (o **truque do kernel**). Os do livro:
- **Linear:** $K = \sum_j x_{ij} x_{i'j}$, o classificador de vetores de suporte.
- **Polinomial** de grau d: $K = (1 + \sum_j x_{ij} x_{i'j})^d$, equivalente a usar todos os produtos das features até o grau d. No scikit-learn, `kernel="poly"`, `degree=d`, `coef0=1` e `gamma`, que multiplica o produto interno.
- **Radial** (*radial basis function*, RBF): $K = \exp(-\gamma \sum_j (x_{ij} - x_{i'j})^2)$. Pontos longe de x têm K quase zero e quase não pesam na previsão: o radial se comporta como um método local, parecido com o KNN. Quanto maior o γ, mais local e flexível a fronteira, e maior o risco de [sobreajuste](#overfitting-sobreajuste). O espaço ampliado tem dimensão infinita, e só o truque do kernel torna o cálculo possível.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seções 3 e 4), nenhum kernel ganha do SVM linear. O 5-fold com minutos sorteados escolhe kernels flexíveis (polinomial de grau 3 no WDO, radial com γ = 10 no WIN), que erram 39,78% e 37,81% no teste; os blocos de pregões escolhem radiais suaves. Com γ = 10, a AUC do WDO é de 0,7877 no treino e 0,6017 no teste.

### Máquina de vetores de suporte (*support vector machine*, SVM)
O classificador de vetores de suporte com um kernel não linear; o nome também se usa para a família toda, inclusive o caso linear. Escolhem-se o kernel, os seus parâmetros (d, γ) e o C por validação cruzada.
- **Custo:** o `SVC` resolve um problema com uma variável por observação, e o tempo cresce entre o quadrado e o cubo do número de observações. Com milhões de pontos, usa-se o SVM linear (`LinearSVC`) ou aproximações do kernel ([Nyström](#aproximação-de-nyström-nyström-approximation), `RBFSampler`).
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 9), nem o kernel radial acha sinal na direção do minuto seguinte: no WIN, AUC de 0,5093 no teste.

### Um contra um × um contra todos (*one-versus-one* × *one-versus-all*)
Duas formas de levar o SVM, que separa duas classes, para K classes. **Um contra um:** ajusta-se um SVM para cada par de classes, K(K−1)/2 ao todo, e cada ponto vai para a classe que ganhou mais vezes. **Um contra todos** (*one-versus-rest*): um SVM para cada classe contra as demais, K ao todo, e cada ponto vai para a classe com a maior $f_k(x)$, a mais confiante.
- **No scikit-learn:** o `SVC` usa um contra um internamente; o `LinearSVC`, um contra todos.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 5), com três classes de intensidade, um contra um empata com a logística multinomial (47,30% de acerto contra 47,67% no WDO), e um contra todos é o pior no WDO (42,59%) e o melhor no WIN (45,41%).

### Perda hinge (*hinge loss*) e a relação com a regressão logística
O classificador de vetores de suporte pode ser reescrito como "perda + penalidade", como o [ridge](#ridge-ridge-regression):

$$\min_{\beta_0, \beta} \sum_i \max[0, 1 - y_i f(x_i)] + \lambda \sum_j \beta_j^2.$$

A **perda hinge** é zero para as observações do lado certo da margem ($y_i f(x_i) \ge 1$), por isso só os vetores de suporte afetam a solução, e cresce linearmente para as demais. λ grande corresponde ao orçamento C grande do livro (C pequeno no scikit-learn). A perda da regressão logística, $\log(1 + e^{-y_i f(x_i)})$, nunca é exatamente zero, mas fica muito pequena longe da fronteira, e as duas curvas têm forma parecida (figura 9.12 do livro). Por isso os dois métodos costumam dar resultados próximos; pelo livro, o SVM tende a ir melhor quando as classes estão bem separadas, e a logística, quando se sobrepõem. Uma diferença prática: a logística estima probabilidades; o SVM dá só uma pontuação.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 6), com pouca penalidade (C = 0,1) e as 4 features da logística, a correlação entre os coeficientes do SVM e os da logística é de 0,9996 no WDO, e os dois põem 96,5% dos minutos do teste na mesma classe.

### Regressão por vetores de suporte (*support vector regression*, SVR) e perda insensível a ε (*ε-insensitive loss*)
A extensão do SVM para a regressão. Troca o erro quadrático pela perda $\max(0, |y_i - f(x_i)| - \varepsilon)$: resíduos menores que ε não custam nada, e os maiores custam linearmente, como na **regressão pela mediana** (*least absolute deviations*), que minimiza $\sum_i |y_i - f(x_i)|$ e estima a mediana condicional de y, e não a média. Os vetores de suporte são as observações fora do tubo de largura ε em torno de f(x). Com ε = 0, a SVR é uma regressão pela mediana com a penalidade do ridge.
- **No scikit-learn:** `SVR` (com kernel) e `LinearSVR(epsilon=..., C=...)`; a regressão pela mediana está em `statsmodels` (`QuantReg`, com `q=0.5`).
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 7), a SVR do \|retorno\| seguinte fica entre os mínimos quadrados e a regressão pela mediana: no WDO, R² de 18,1% no teste (contra 19,4% e 15,7%) e erro absoluto médio de 2,029 bps (contra 2,054 e 1,989).

### Escalonamento de Platt (*Platt scaling*)
O SVM dá uma pontuação f(x), não uma probabilidade. O escalonamento de Platt (1999) ajusta uma logística do rótulo na pontuação, $P(y = 1 \mid x) = 1/(1 + e^{a f(x) + b})$, usando pontuações fora da amostra para não reaproveitar o ajuste do treino. Como a logística é monótona, a ordem das pontuações não muda: a AUC é a mesma, e só o nível das probabilidades se acerta.
- **No scikit-learn:** `SVC(probability=True)` faz isso com uma validação cruzada interna de 5 folds com observações sorteadas; `CalibratedClassifierCV(method="sigmoid")` aceita qualquer esquema de folds.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seções 2 e 10), as probabilidades vêm de uma logística ajustada nas pontuações dos blocos de pregões, e a probabilidade no teste é a média das dos 5 modelos dos blocos: com C pequeno, a escala da pontuação cresce com o número de minutos do ajuste. No minuto agitado do WDO, os SVMs com Platt reduzem o log-loss da logística do HAR em 0,0100 e 0,0119, e a própria logística, recalibrada do mesmo jeito, em 0,0092: o ganho vem da recalibração. Na seção 13, Platt piora as logísticas no minuto extremo do WIN (6,2 e 7,0 erros-padrão), porque a inclinação do treino não se repete no teste.

### Pesos por classe (*class weights*)
Com uma classe rara, os erros nela pesam pouco na soma das perdas, e o classificador tende a nunca prevê-la. Pesos por classe multiplicam a perda de cada observação por um peso da sua classe; com `class_weight="balanced"`, o peso é o inverso da frequência da classe, n/(2·n_k), e as duas classes passam a pesar o mesmo no total. O efeito se parece com baixar o [limiar de decisão](#limiar-de-decisão-decision-threshold), mas acontece durante o ajuste e, em geral, também muda a direção da fronteira.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 8), no minuto extremo, os pesos não mudam a AUC do SVM (0,8019 com e sem pesos no WIN), mas fazem o SVM marcar 84,0% dos extremos em vez de 14,9%, com 40,9% dos minutos do teste marcados. Com C tão pequeno (0,00001), a direção da fronteira não muda, e os pesos equivalem exatamente a baixar o limiar.

### Classificador do centroide mais próximo (*nearest centroid classifier*) e LDA diagonal (*diagonal LDA*)
Classifica cada ponto pela classe de média (centroide) mais próxima. Com as features padronizadas e duas classes, a fronteira é um hiperplano perpendicular à diferença entre as médias das classes, $\beta \propto \bar x_1 - \bar x_0$. É uma [LDA](#análise-discriminante-linear-linear-discriminant-analysis-lda) que supõe as features não correlacionadas e com a mesma variância (a **LDA diagonal**, com matriz de covariância diagonal): ignora as correlações entre as features. Estima só as médias das classes, sem a matriz de covariância: tem poucos parâmetros e muito viés, e costuma ir melhor que a LDA completa quando há muitas features para o número de observações ou pouco sinal; é a base dos centroides encolhidos de Tibshirani et al. (2002), em genômica.
- **O limite de dois métodos penalizados:** o SVM com C → 0 (o C do scikit-learn; no livro, o orçamento infinito), em que todos os pontos ficam dentro da margem e $\beta \propto \sum_i y_i x_i$; e a logística ridge com λ → ∞, em que os coeficientes ficam no primeiro passo do gradiente a partir de β = 0, $\beta \propto \sum_i (y_i - \bar y) x_i$. Com as features centradas (como depois da padronização), os dois apontam na direção da diferença das médias; o corte depende de como cada um trata o intercepto. No SVM, a forma fechada vale com o intercepto penalizado, como no `LinearSVC`.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seções 2 e 12), a validação por blocos leva o SVM linear com as 48 features a esse limite (correlação de 0,99 com a diferença das médias). A logística ridge com C = 0,000001 chega à mesma direção (correlação de 1,000), mas erra de 50,11% a 55,79% na validação: o seu intercepto não é penalizado, e, com os coeficientes quase zerados, nas dobras em que uma classe é maioria no treino, quase todos os minutos caem nela.

### Degeneração do SVM (*degenerate SVM solution*)
Com classes muito misturadas e de tamanhos diferentes, a solução do SVM pode ser β = 0, com todos os pontos na classe maior (Rifkin, Pontil e Verri, 1999). Com β = 0 e o intercepto em −1 (a classe maior codificada como −1), os pontos da classe maior ficam exatamente sobre a margem, sem [perda hinge](#perda-hinge-hinge-loss-e-a-relação-com-a-regressão-logística), e cada ponto da classe menor custa 2. Inclinar a fronteira em qualquer direção põe parte da classe maior dentro da margem; se a separação entre as classes é fraca, isso custa mais do que rende na classe menor, e β = 0 é o mínimo. A pontuação fica constante, ou quase (resíduos numéricos), e a AUC não quer dizer nada.
- **Como notar:** a norma dos coeficientes vai a zero, e todos os pontos são previstos na mesma classe. Uma AUC perto de 0,5 que muda de um C para outro sem explicação pede essa conferência.
- **No `LinearSVC`:** como o intercepto também é penalizado, com C pequeno ele não chega a ±1, e o SVM fica no [classificador de médias](#classificador-do-centroide-mais-próximo-nearest-centroid-classifier-e-lda-diagonal-diagonal-lda); a degeneração aparece a partir de algum C.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 11), o SVM de direção do WDO degenera com C = 0,01 e 0,1: no treino, só 43,27% dos minutos são de alta, porque os 15,23% sem variação contam como "não sobe". Os ajustes convergem (20 e 117 iterações), e inclinar a fronteira a partir de β = 0 e b = −1 aumenta o objetivo em todas as direções testadas: é um mínimo de fato. A AUC de 0,4969 com C = 0,1, na seção 9, era a de uma pontuação praticamente constante.

### Calibração isotônica (*isotonic regression*, *isotonic calibration*)
Recalibra as probabilidades com a função em escada, não decrescente, que minimiza o erro quadrático entre o rótulo e a probabilidade recalibrada (a **regressão isotônica**, calculada pelo algoritmo *pool adjacent violators*). Como o [escalonamento de Platt](#escalonamento-de-platt-platt-scaling), preserva a ordem dos casos (só os empates criados nos degraus mexem um pouco na AUC). Ao contrário dele, não supõe uma forma: corrige qualquer distorção monótona. O preço é a variância: com poucos casos, ou com uma classe rara, cada degrau é estimado com pouca informação (Zadrozny e Elkan, 2002; Niculescu-Mizil e Caruana, 2005).
- **No scikit-learn:** `IsotonicRegression(out_of_bounds="clip")` ou `CalibratedClassifierCV(method="isotonic")`.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 13), ajustada nas probabilidades fora da amostra dos blocos de pregões, é a única recalibração que melhora de forma clara as logísticas no minuto extremo dos dois ativos (de 2,1 a 3,1 erros-padrão), e leva a logística do HAR no minuto agitado do WIN de 0,6496 para 0,6418, no nível da floresta; mas piora a floresta no minuto agitado do WDO (3,7 erros-padrão).

### Aproximação de Nyström (*Nyström approximation*)
Torna um [kernel](#kernel-e-truque-do-kernel-kernel-kernel-trick) viável com muitas observações. Sorteiam-se m observações do treino (os **pontos de referência**, *landmarks*), calcula-se o kernel entre cada observação e esses m pontos, e as m colunas resultantes, multiplicadas por $K_{mm}^{-1/2}$ (a raiz inversa da matriz do kernel entre os pontos sorteados), viram as features de um modelo linear. O produto interno dessas features aproxima o kernel: $K \approx K_{nm} K_{mm}^{-1} K_{mn}$ (Williams e Seeger, 2001). O custo, que no `SVC` cresce entre o quadrado e o cubo do número de observações, passa a crescer linearmente, e a qualidade depende de m e de quão suave é o kernel.
- **No scikit-learn:** `Nystroem(kernel="rbf", gamma=..., n_components=m)` num `make_pipeline` antes do `LinearSVC`. A alternativa é o `RBFSampler` (*random Fourier features*), que não usa os dados para escolher a base.
- **Aqui:** no [cap. 9](notebooks/ch09_svm.ipynb) (seção 14), com 500 pontos, a aproximação reproduz o SVM com o kernel radial exato com as 4 features (correlação de 1,0 entre as pontuações no teste). Com as 48 features, o kernel radial não melhora: a AUC do WDO cai para 0,6578, e o log-loss fica 0,0058 acima do da floresta do cap. 8 (2,7 erros-padrão). A explicação mais provável é que, com tantas features pouco informativas, a distância do kernel radial seja dominada por elas ([maldição da dimensionalidade](#maldição-da-dimensionalidade-curse-of-dimensionality)); a validação prefere o γ mínimo, o kernel mais suave.
- **Cuidado com o corte:** as features do Nyström não são centradas. Com o intercepto penalizado (`LinearSVC`) e C muito pequeno, o intercepto fica perto de zero e não compensa o deslocamento, e o corte em f(x) = 0 sai do lugar: no cap. 9, com C = 0,001, o erro de validação fica entre 49,71% e 55,90% com a AUC quase igual à dos outros C.

## Aprendizado profundo (ISLP cap. 10)

### Rede neural de camada única (*single-layer neural network*) e unidades ocultas (*hidden units*)
Um modelo $f(X) = \beta_0 + \sum_{k=1}^{K} \beta_k A_k$, em que cada **ativação** $A_k = g(w_{k0} + \sum_j w_{kj} X_j)$ é uma combinação linear dos preditores passada por uma função não linear g. As K ativações formam a **camada oculta**: são K features novas, construídas a partir dos dados em vez de escolhidas à mão, como as funções de base do cap. 7. Na regressão, ajusta-se minimizando o RSS. Com p preditores, são K(p + 1) pesos na camada oculta e K + 1 na saída.
- **Interações:** mesmo com uma camada só, a não linearidade de g cria interações. Com g(z) = z², dois preditores e duas unidades, dá para obter $\frac{1}{4}(X_1 + X_2)^2 - \frac{1}{4}(X_1 - X_2)^2 = X_1 X_2$ (ver [interação](#interação-sinergia-interaction-e-princípio-hierárquico-hierarchical-principle)). Sem a não linearidade, a rede inteira seria só um modelo linear.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 1), uma rede com 50 unidades ReLU, dropout de 0,4 e as 48 features empata com o [HAR da amplitude](#modelo-har-heterogeneous-autoregressive) no \|retorno\| do minuto seguinte (R² no teste de 19,35% contra 19,36% no WDO e de 16,64% contra 16,39% no WIN), com 2.501 parâmetros contra 4.

### Função de ativação (*activation function*): sigmoide e ReLU
A função g aplicada dentro de cada unidade oculta. A **sigmoide**, $g(z) = e^z/(1 + e^z)$, é a mesma da regressão logística e transforma z em um número entre 0 e 1. A **ReLU** (*rectified linear unit*), $g(z) = \max(0, z)$, zera os valores negativos e deixa os positivos passarem; é a escolha padrão hoje, por ser barata de calcular e de derivar. O que importa é que g não seja linear: é ela que dá à rede a capacidade de representar curvas e interações.

### Rede de várias camadas (*multilayer neural network*), softmax e entropia cruzada
Várias camadas ocultas em sequência: a primeira transforma os X, a segunda transforma as ativações da primeira, e assim por diante. Na classificação com M classes, a camada de saída tem M unidades $Z_m$, convertidas em probabilidades pela [softmax](#logística-multinomial-multinomial-logistic-regression-e-softmax), $f_m(X) = e^{Z_m} / \sum_{l} e^{Z_l}$, e o ajuste minimiza a [entropia cruzada](#log-loss-entropia-cruzada-cross-entropy-e-brier), $-\sum_i \sum_m y_{im} \log f_m(x_i)$.
- **Exemplo do livro (MNIST, dígitos manuscritos):** 784 pixels de entrada, camadas de 256 e 128 unidades e 10 saídas, num total de 235.146 parâmetros. Com regularização, erra cerca de 2% no teste, contra cerca de 7% da logística multinomial e cerca de 13% da LDA.
- **Zero camadas ocultas:** com a softmax na saída e a entropia cruzada como perda, uma rede sem nenhuma camada oculta é exatamente a [logística multinomial](#logística-multinomial-multinomial-logistic-regression-e-softmax): a entropia cruzada é menos a log-verossimilhança dela. Ajustá-la assim, com descida do gradiente estocástica no PyTorch, compensa quando o problema é grande demais para os métodos usuais.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 2), a mesma arquitetura, com as 48 features e uma saída sigmoide, classifica o minuto seguinte agitado com AUC no nível da logística e da floresta (0,6768 no WDO e 0,6832 no WIN). O log-loss melhora no WIN (0,0035 abaixo da logística com 48 features, erro-padrão de 0,0017) e piora no WDO (0,0070 acima, erro-padrão de 0,0041).

### Descida do gradiente (*gradient descent*) e retropropagação (*backpropagation*)
O ajuste de uma rede minimiza uma função objetivo R(θ) sobre todos os pesos θ. Ela **não é convexa**: tem vários mínimos locais, e a solução depende do ponto de partida. A descida do gradiente começa de pesos aleatórios pequenos e anda, a cada passo, contra o gradiente: $\theta^{m+1} = \theta^m - \rho \nabla R(\theta^m)$, em que ρ é a **taxa de aprendizado**. A **retropropagação** é o jeito de calcular esse gradiente: a regra da cadeia, aplicada da saída para a entrada, camada por camada, aproveitando as contas já feitas na camada seguinte.
- **Aprender devagar:** um ρ pequeno e poucas iterações são, eles mesmos, uma forma de regularização (ver [parada antecipada](#parada-antecipada-early-stopping)); a mesma ideia do encolhimento no [boosting](#encolhimento-ou-taxa-de-aprendizado-shrinkage-learning-rate).

### Minilotes (*minibatches*), época (*epoch*) e descida do gradiente estocástica (*SGD*)
Em vez de calcular o gradiente com todas as n observações a cada passo, sorteia-se um **minilote** pequeno (por exemplo, 128 observações) e dá-se um passo com o gradiente dele. Cada passo é mais ruidoso, mas muito mais barato, então cabem muito mais passos no mesmo tempo, e o aprendizado acelera. Uma **época** é o número de passos necessários para percorrer o treino uma vez: com 48.000 observações e lotes de 128, são 375 passos. O ruído dos minilotes ainda pode ajudar a escapar de mínimos locais ruins.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb), lotes de 512 minutos, com o otimizador [Adam](#adam-e-rmsprop-otimizadores-com-passo-adaptativo).

### Regularização de redes: ridge (*weight decay*), dropout e parada antecipada
Com centenas de milhares de parâmetros, uma rede se ajusta demais ao treino se nada a segurar. Três freios:
- **Ridge ou lasso nos pesos:** soma-se $\lambda \sum_j \theta_j^2$ (ou $\lambda \sum_j |\theta_j|$) ao objetivo, como no [ridge](#ridge-ridge-regression); na literatura de redes, o ridge se chama *weight decay* (com o Adam, há uma diferença: ver [Adam e RMSprop](#adam-e-rmsprop-otimizadores-com-passo-adaptativo)).
- **Dropout:** a cada passo do ajuste, remove-se ao acaso uma fração φ das unidades de uma camada; os pesos das que ficam são multiplicados por 1/(1 − φ) para compensar. Nenhuma unidade pode depender demais de outra específica, o que funciona como uma regularização.
- **[Parada antecipada](#parada-antecipada-early-stopping):** acompanha-se o erro num conjunto de validação a cada época e para-se quando ele deixa de cair.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 3), com a época escolhida nos 5 últimos pregões do treino, a rede de camada única vai igual sem regularização, com ridge ou com dropout (de 19,35% a 19,53% de R² no teste do WDO e de 16,23% a 16,64% no WIN). Sem a parada, depois de 60 épocas, a rede sem regularização cai para 16,21% e 12,53%; com dropout de 0,4, fica em 19,06% e 16,00%.

### Hiperparâmetros de uma rede (*network tuning*)
O que se escolhe antes do ajuste, por validação: o número de camadas ocultas e de unidades por camada; a força da regularização (λ do ridge ou do lasso, taxa φ de dropout); e os detalhes da descida do gradiente (taxa de aprendizado, tamanho do minilote, número de épocas, aumento de dados). Com tantas escolhas, o ajuste de uma rede leva tempo e alguma experiência; os modelos dos capítulos anteriores têm um ou dois hiperparâmetros.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb), as arquiteturas são as dos labs do livro, sem escolha por validação; o número de épocas é escolhido nos 5 últimos pregões do treino. Na seção 3, três forças do ridge aparecem lado a lado; na autorregressão (seção 4), o λ é escolhido na mesma validação.

### Adam e RMSprop (otimizadores com passo adaptativo)
Variantes da [descida do gradiente estocástica](#minilotes-minibatches-época-epoch-e-descida-do-gradiente-estocástica-sgd) que ajustam o tamanho do passo de cada peso. O **RMSprop** divide o gradiente de cada peso pela raiz de uma [média móvel exponencial](#média-móvel-exponencial-exponentially-weighted-moving-average-ewma) dos seus quadrados: pesos com gradientes grandes e ruidosos andam menos, e os com gradientes pequenos andam mais. O **Adam** (*adaptive moment estimation*) faz o mesmo e, além disso, usa uma média móvel do próprio gradiente (o "momento"), que suaviza a direção dos passos. São os otimizadores mais usados em redes; a taxa de aprendizado ρ continua sendo uma escolha, mas o ajuste fica menos sensível a ela.
- **Ridge no Adam:** o `weight_decay` do Adam do PyTorch soma λθ ao gradiente, o que equivale ao ridge com penalidade (λ/2)‖θ‖². No Adam, isso não é o mesmo que encolher os pesos diretamente a cada passo; a versão que faz isso se chama AdamW.
- **Aqui:** o lab do livro usa RMSprop; no [cap. 10](notebooks/ch10_deep_learning.ipynb), Adam com lotes de 512 minutos e ρ = 0,001 nas redes densas e 0,003 nas recorrentes.

### Reprodutibilidade e semente no ajuste de redes (*seed*)
Ajustar a mesma rede duas vezes nos mesmos dados dá resultados diferentes, porque o ajuste tem sorteios: os pesos iniciais, a ordem dos minilotes, o dropout e o aumento de dados. Como o objetivo não é convexo, cada sorteio pode levar a um mínimo local diferente. Para reproduzir um resultado, fixa-se a [semente](#número-de-reamostragens-b-ruído-de-monte-carlo-e-semente-seed) de todos os geradores envolvidos; o laboratório do livro usa `seed_everything(0, workers=True)`, do `pytorch_lightning`, e `torch.use_deterministic_algorithms(True, warn_only=True)`. Em GPU, algumas operações não são determinísticas, e a semente precisa ser a mesma em cada dispositivo.
- **Na análise:** a diferença entre ajustes com sementes diferentes é uma medida da variância do próprio ajuste. Vale rodar algumas sementes e olhar a média e a dispersão; escolher a semente que deu o melhor resultado é *data snooping*.
- **Média de várias sementes (*seed ensemble*):** a média das previsões de redes ajustadas com sementes diferentes reduz essa variância, como a média de árvores no [bagging](#bagging-bootstrap-aggregation), e torna a comparação entre arquiteturas menos dependente da sorte.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 5), as 5 sementes da RNN com janela de 30 minutos dão R² no teste de 18,52% a 18,70% (WDO) e de 14,22% a 15,17% (WIN); a média das previsões, 18,92% e 15,18%, fica acima da melhor semente.

### Rede neural convolucional (*convolutional neural network*, CNN)
Uma rede feita para imagens. Em vez de ligar cada pixel a cada unidade, ela usa **filtros de convolução**: pequenas matrizes (por exemplo, 3 × 3) que percorrem a imagem e respondem forte onde a imagem se parece com o filtro (uma borda, uma textura). Os filtros não são escolhidos à mão: são pesos aprendidos no ajuste. Uma **camada de convolução** aplica muitos filtros e produz muitos **canais** (mapas de características); uma imagem colorida já entra com 3 canais (vermelho, verde e azul). As camadas iniciais detectam formas simples, e as seguintes combinam essas formas em padrões mais complexos. A arquitetura típica alterna convolução e [agrupamento](#agrupamento-pooling), achata o resultado e termina em camadas comuns com softmax.
- **Pesos compartilhados:** o mesmo filtro é usado em todas as posições da imagem, o que corta drasticamente o número de parâmetros e faz o padrão ser reconhecido onde quer que apareça.
- **Mapas de características tridimensionais:** a imagem colorida de entrada é um bloco altura × largura × 3 canais. Cada filtro da primeira camada também tem 3 canais (por exemplo, 3 × 3 × 3) e, somando as respostas dos três, produz um único mapa bidimensional. Com 8 filtros, a saída volta a ser um bloco tridimensional, agora com 8 canais, um por filtro: a terceira dimensão deixa de ser cor e passa a ser quanto cada padrão aparece em cada lugar. Na camada seguinte, cada filtro tem 8 canais.
- **Tamanho fixo:** a rede espera uma entrada de dimensões fixas; imagens de tamanhos diferentes precisam ser redimensionadas antes, no pré-processamento.
- **Onde brilham:** em problemas cuja informação está em imagens, como o diagnóstico por imagens médicas: os filtros aprendem sozinhos quais características importam.

### Agrupamento (*pooling*)
Uma camada que resume cada bloco da imagem num número só. No *max pooling* 2 × 2, cada bloco de 2 × 2 pixels vira o maior valor dele, o que reduz a imagem à metade em cada dimensão. Além de diminuir o tamanho, dá alguma invariância de posição: se o padrão está em algum lugar do bloco, o valor máximo o registra.

### Aumento de dados (*data augmentation*)
Multiplicar as imagens de treino com distorções aleatórias que não mudam o rótulo: deslocar, girar, ampliar, espelhar, cisalhar. Um gato girado continua um gato. Cria-se uma nuvem de imagens em torno de cada original, todas com o mesmo rótulo, e a rede aprende a classificar a nuvem inteira, não só o ponto: é uma forma de regularização, que o livro compara ao ridge. Na prática, as distorções são geradas na hora, a cada minilote, sem armazenar cópias.
- **Limites:** as versões distorcidas não são observações independentes da original, então ampliar o treino sem parar não elimina o overfitting. E aumentar dados não é acrescentar informação nova sobre a foto (data, local): é variar a mesma imagem mantendo o rótulo.

### Classificador pré-treinado (*pretrained classifier*) e congelamento de pesos (*weight freezing*)
Usar uma rede já treinada num banco de imagens enorme (no livro, a resnet50, treinada no imagenet) para um problema novo. As camadas convolucionais aprenderam a detectar formas gerais, que servem para quase qualquer imagem; mantêm-se esses pesos fixos (**congelados**) e treinam-se só as últimas camadas com os dados novos. Funciona mesmo com poucos dados próprios. A mesma ideia aparece nos [embeddings de palavras](#one-hot-e-embedding-de-palavras-one-hot-encoding-word-embedding) pré-treinados.
- **No livro:** a resnet50 é usada como está, sem novo treino, para classificar seis fotos dos autores nas categorias do imagenet; o congelamento de pesos aparece ao falar dos embeddings de palavras pré-treinados (10.4). Treinar só as últimas camadas com dados próprios é a prática comum (aprendizado por transferência, *transfer learning*), mas não é o que o exemplo do livro faz.

### Saco de palavras (*bag-of-words*) e n-gramas
Um jeito de transformar documentos em features: escolhe-se um dicionário (no livro, as 10.000 palavras mais frequentes) e cada documento vira um vetor de 10.000 posições, com 1 onde a palavra aparece e 0 onde não aparece. Com isso, documentos de qualquer tamanho viram vetores do mesmo tamanho, e quase todas as posições são zero, o que permite armazená-los como matriz esparsa.
- **O que se perde:** a ordem e o contexto das palavras. "Não é bom" e "é bom, não?" ficam parecidos. O **saco de n-gramas** recupera um pouco disso, contando também pares ou trios de palavras seguidas.
- **O que não resolve:** grafias diferentes da mesma palavra (erros de digitação, variações) contam como palavras diferentes.
- **No livro (críticas de filmes do IMDB):** a regressão logística com lasso e uma rede de duas camadas sobre o saco de palavras têm desempenho parecido.

### One-hot e embedding de palavras (*one-hot encoding*, *word embedding*)
Para que uma rede leia um texto em ordem, cada palavra precisa virar um vetor. O **one-hot** usa um vetor do tamanho do dicionário, com 1 só na posição da palavra: enorme, esparso e sem noção de semelhança (todas as palavras ficam à mesma distância umas das outras). O **embedding** representa cada palavra num espaço de poucas dimensões (por exemplo, 32), em que palavras de uso parecido ficam próximas. A matriz de embedding pode ser aprendida junto com a rede (uma **camada de embedding**) ou vir pronta de um corpus grande, como word2vec ou GloVe, e ficar congelada.

### Rede neural recorrente (*recurrent neural network*, RNN)
Uma rede para sequências $X_1, \dots, X_L$ (palavras de um documento, dias de uma série). Ela lê um elemento por vez e mantém uma camada oculta que carrega o que já viu: $A_\ell = g(w_0 + W X_\ell + U A_{\ell-1})$, e a saída é $O_\ell = \beta_0 + \beta^\top A_\ell$. Por isso a RNN representa o contexto, ao contrário do saco de palavras: o estado em cada posição depende do que veio antes.
- **Pesos compartilhados:** W, U e β são os mesmos em todas as posições; a rede não tem um conjunto de pesos para cada passo, e o número de parâmetros não cresce com L.
- **Uma saída só:** para classificar um documento, só a última saída $O_L$ interessa; as intermediárias são subprodutos.
- **Limitação:** a RNN simples esquece o começo de sequências longas; o livro a mostra perdendo para o saco de palavras nas críticas de filmes. A [LSTM](#lstm-long-short-term-memory) corrige parte disso.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seções 5 e 8), uma RNN com 12 unidades tem 248 parâmetros com qualquer janela, e 93,2% (WDO) e 98,7% (WIN) da sensibilidade da previsão ficam nos últimos 10 minutos.

### Gradiente que some ou explode (*vanishing* e *exploding gradient*) e retropropagação no tempo (*backpropagation through time*)
Na [RNN](#rede-neural-recorrente-recurrent-neural-network-rnn), o gradiente é calculado percorrendo a sequência de trás para a frente: a **retropropagação no tempo**. O efeito da entrada de k passos atrás sobre a saída passa por k multiplicações pela matriz U e pela derivada da ativação. Se essas multiplicações encolhem o sinal, o efeito cai geometricamente com k, e a rede não aprende dependências longas (o gradiente **some**); se aumentam, ele **explode**, e o ajuste fica instável. É a limitação da RNN simples que a [LSTM](#lstm-long-short-term-memory) ataca.

- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 5), a RNN com janelas de 30 e 60 minutos dá o mesmo R² de validação e de teste até a segunda casa decimal: os minutos de 31 a 60 atrás não chegam à previsão. Não é só o gradiente que some: ajustada para a volatilidade dos próximos 30 minutos, a mesma RNN deixa só 57,0% do peso nos últimos 10 minutos no WDO (seção 10.2), contra 93,2% no minuto seguinte.

### LSTM (*long short-term memory*)
Uma versão da RNN com duas trilhas de memória: a ativação de curto prazo, como na RNN comum, e uma de longo prazo, que a rede aprende quando atualizar e quando preservar. Com isso, informação do começo de uma sequência longa chega ao fim sem se diluir. No livro, nas críticas de filmes, a LSTM fica bem acima da RNN simples e chega perto do saco de palavras.
- **Como funciona:** além do estado de curto prazo $h_\ell$, a LSTM carrega uma **célula** $c_\ell$, atualizada por três **portões**, números entre 0 e 1 calculados a cada passo a partir da entrada $X_\ell$ e do estado anterior $h_{\ell-1}$: o de **esquecer** ($f_\ell$, quanto da célula anterior fica), o de **entrada** ($i_\ell$, quanto da informação nova $\tilde c_\ell$ entra) e o de **saída** ($o_\ell$, quanto da célula aparece no estado). A atualização é $c_\ell = f_\ell \odot c_{\ell-1} + i_\ell \odot \tilde c_\ell$ e $h_\ell = o_\ell \odot \tanh(c_\ell)$. Como a célula é atualizada por soma, e não por uma nova multiplicação por U a cada passo, a informação e o gradiente atravessam a sequência sem sumir quando o portão de esquecer fica perto de 1 (ver [gradiente que some](#gradiente-que-some-ou-explode-vanishing-e-exploding-gradient-e-retropropagação-no-tempo-backpropagation-through-time)). São 4 conjuntos de pesos no lugar de 1: com o mesmo número de unidades, cerca de 4 vezes os parâmetros da RNN.
- **Ligação com volatilidade:** com $f_\ell = \lambda$ e $i_\ell = 1 - \lambda$ fixos, a célula é exatamente uma [média móvel exponencial](#média-móvel-exponencial-exponentially-weighted-moving-average-ewma) de $\tilde c$. Na LSTM, o fator de decaimento é aprendido e muda a cada passo conforme o que entra.
- **Por que ela, no cap. 10:** das variações da RNN que o livro cita (LSTM, camadas empilhadas, leitura bidirecional, Seq2Seq, convolução numa dimensão), é a que ele ajusta e compara com a RNN simples, e a única que ataca a perda de memória; as camadas empilhadas mantêm o problema em cada camada, a leitura bidirecional e o Seq2Seq servem a textos e traduções, e a convolução troca a memória por filtros curtos, em vez de corrigir a perda de memória.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seções 6 a 8), a LSTM com 12 unidades (932 parâmetros) lembra mais que a RNN (68,7% e 91,3% da sensibilidade nos últimos 10 minutos, contra 93,2% e 98,7%), mas não prevê melhor: contra a RNN, −0,19 ponto de R² no WDO e +0,52 no WIN, com erros-padrão de 0,16 e 0,35. O [relatório do cap. 10](relatorios/ch10_deep_learning.md#o-modelo-mais-profundo-por-que-a-lstm-e-como-ela-funciona) explica a escolha. Na volatilidade dos próximos 30 minutos (seção 10), as duas redes passam o HAR no WIN (a LSTM, com R² de 52,28% contra 47,21% do HAR com o mesmo horário), mas não pela memória longa: a RNN, que quase só usa os últimos 30 minutos, também passa.

### RNN em séries temporais e autorregressão (*autoregression*)
Uma única série longa vira muitas observações: cada janela $v_{t-L}, \dots, v_{t-1}$ é uma sequência de entrada, e o valor seguinte $v_t$ é o alvo, o que dá T − L pares. É a mesma tabela que se monta para ajustar uma **autorregressão** de ordem L por mínimos quadrados; a RNN só processa cada linha em ordem, com os mesmos pesos a cada defasagem. Por isso ela não estima um coeficiente livre por defasagem: os pesos compartilhados impõem uma estrutura aos coeficientes da autorregressão.
- **No livro (NYSE):** prevendo o volume negociado com as cinco defasagens de volume, retorno e volatilidade, a RNN fica praticamente empatada com a autorregressão linear: no lab, R² no teste de cerca de 0,41 nas duas. Com o dia da semana como feature extra, a autorregressão sobe para cerca de 0,46.
- **Janelas sobrepostas:** janelas vizinhas compartilham quase todos os pontos, então não são observações independentes (ver [retornos sobrepostos](#retornos-sobrepostos-overlapping-returns)). A validação precisa respeitar o tempo: no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 5), validar a RNN em 20% das janelas sorteadas estima R² de 24,64% (WDO) e 29,36% (WIN), contra 18,76% e 15,41% no teste.
- **Relação com o projeto:** o [HAR](#modelo-har-heterogeneous-autoregressive) é uma autorregressão numa série só, com as defasagens agrupadas em médias; a tabela de treino sai do mesmo jeito.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seções 4 a 7), com o \|retorno\| do minuto seguinte, a autorregressão por mínimos quadrados piora com a janela (de 15,22% de R² no teste com 5 minutos para 7,78% com 60, no WIN), e a com ridge se recupera (14,58% com 60). A RNN empata com a autorregressão com ridge (+0,44 ponto no WDO e −0,04 no WIN, com erros-padrão de 0,48 e 0,49), e nenhuma das duas passa o HAR da amplitude.
- **Na volatilidade dos próximos 30 minutos** (seção 10.1), no WIN, a autorregressão linear com a janela de 60 minutos e as mesmas entradas das redes empata com elas na validação (69,16% de R² com ridge, contra 69,27% da RNN e 68,50% da LSTM), mas cai no teste para 41,71%, contra 50,85% e 52,28%. Com 307 coeficientes livres, o resultado dela depende muito do λ; as redes, com pesos compartilhados, perdem da validação para o teste o mesmo que o HAR.

### Achatamento (*flattening*) e autorregressão não linear (*nonlinear AR*)
O livro chama de **achatamento** tratar uma janela de L passos × p séries como um vetor de L·p features, sem ordem: é o que a [autorregressão](#rnn-em-séries-temporais-e-autorregressão-autoregression) faz. Uma rede densa sobre esse vetor é uma **autorregressão não linear**. No lab do livro (NYSE), tirar a camada recorrente da RNN dá a autorregressão não linear, e tirar também a camada oculta, a linear. Comparar as três separa o que vem da não linearidade do que vem de ler a janela em ordem.

- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 5), a autorregressão não linear do lab (32 unidades, janela de 5 minutos) fica abaixo da linear no WDO (16,43% contra 17,28% de R² no teste) e empata no WIN (15,37% contra 15,22%): a não linearidade, sozinha, não ajuda.

### Preenchimento da janela (*padding*) e indicador de posição (*mask*)
Quando a janela de L minutos cairia antes do começo da série (aqui, antes da abertura do pregão ou de uma pausa), as posições que faltam são preenchidas com um valor neutro (0, a média, nas séries padronizadas), e uma coluna extra marca se cada posição existe (1) ou não (0). Assim, todos os minutos entram no ajuste, e o modelo sabe quais valores são de verdade.

- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb), as janelas de 5, 30 e 60 minutos não atravessam a noite nem as pausas do pregão; no começo do dia, as posições anteriores à abertura valem 0 e ficam marcadas com 0 na quinta coluna.

### Sensibilidade a cada entrada (gradiente em relação à entrada; *saliency*)
Uma forma de ver o que um modelo não linear usa: a derivada da previsão em relação a cada entrada, em valor absoluto, na média das observações. Num modelo linear, é o próprio coeficiente; numa rede, muda de observação para observação, e a média resume. Com entradas padronizadas, as sensibilidades ficam na mesma escala e podem ser somadas por grupo (por exemplo, por defasagem).
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 8), com janelas de 60 minutos, a fração do peso nos últimos 10 minutos é de 93,2% (WDO) e 98,7% (WIN) na RNN, 68,7% e 91,3% na LSTM, 36,1% e 32,0% na autorregressão com ridge e 71,1% e 76,3% no HAR da amplitude.

### Quando usar aprendizado profundo
Redes neurais brilham quando há muitos dados, a relação sinal-ruído é alta (imagens, voz, texto) e interpretar o modelo não é prioridade. Fora disso, modelos mais simples costumam empatar: no exemplo do livro com os salários do beisebol (Hitters), regressão linear, lasso e uma rede neural ficam próximos, e o lasso usa poucas variáveis e é fácil de explicar. A recomendação do livro é a navalha de Occam: se um modelo simples faz o mesmo que um complexo, fica-se com o simples.
- **Não são sempre melhores:** quando um modelo linear aproxima bem a realidade, ele empata com a rede ou a supera, porque não paga o custo de variância da flexibilidade.
- **Exemplo da lista:** 120 pacientes, 5 variáveis clínicas, e o objetivo de prever o volume do câncer e saber quais variáveis importam. Poucos dados, medições ruidosas e necessidade de explicar apontam para a regressão linear, e não para uma rede.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb), no \|retorno\| do minuto seguinte, nenhuma rede passa o HAR da amplitude, que tem 4 parâmetros: a rede de camada única empata com ele (seção 1), e a RNN e a LSTM ficam abaixo (seção 7; no WIN, a 2 erros-padrão ou mais). Na classificação, a rede de várias camadas não muda a AUC (seção 2). Na volatilidade dos próximos 30 minutos do WIN, as redes passam no teste todos os modelos lineares (seção 10), mas não pela não linearidade: na validação, a autorregressão linear com a mesma janela chega ao R² delas, e o que as redes fazem melhor é estimar essa relação de forma estável. Mais sinal, sozinho, não basta: no WDO, em que o alvo de 30 minutos é ainda mais previsível (R² de 61,77% do HAR), as redes não passam o HAR.

### Interpolação, dupla descida (*double descent*) e regularização implícita
Uma rede grande costuma ser treinada até **interpolar** o treino (erro de treino zero) e, ainda assim, generalizar bem, o que parece contrariar o [trade-off viés-variância](#trade-off-viés-variância-bias-variance-trade-off). O livro ilustra com [splines naturais](#spline-natural-natural-spline) em 20 pontos: o erro de teste cai, sobe até um pico quando o número de parâmetros chega a 20 (o modelo passa exatamente por todos os pontos, do jeito mais sinuoso) e, acima disso, volta a cair. Esse formato é a **dupla descida**.
- **Por que cai de novo:** com mais parâmetros que pontos, há infinitas soluções de erro zero; escolhendo a de norma mínima (coeficientes pequenos, como no ridge), a curva fica mais suave. A descida do gradiente com taxa de aprendizado pequena, partindo de pesos pequenos, tende a encontrar justamente essa solução: é uma **regularização implícita**.
- **O que não muda:** o trade-off continua valendo; o número de parâmetros só deixa de ser uma boa medida da flexibilidade. O fenômeno aparece mais com relação sinal-ruído alta; com dados ruidosos, interpolar ainda é overfitting, e uma regularização bem escolhida (ridge, lasso) costuma fazer tão bem ou melhor.
- **Aqui:** no [cap. 10](notebooks/ch10_deep_learning.ipynb) (seção 9), com splines naturais em 20 pontos, o formato aparece numa simulação com sinal forte e nos dados (o erro de teste dispara em d = 20 e volta a cair), mas a segunda descida não chega ao melhor modelo com poucos graus de liberdade. Nos dados, o melhor é a reta, e a interpolação de norma mínima erra mais que prever a média (no melhor caso, 59,0 no WDO, contra a variância do alvo de 10,219): com pouco sinal, interpolar é overfitting.

## Análise de sobrevivência e dados censurados (ISLP cap. 11)

### Análise de sobrevivência (*survival analysis*)
O estudo do **tempo até um evento**: a morte de um paciente, o cancelamento de uma assinatura (*churn*), a inadimplência de um empréstimo, a execução de uma ordem no livro. A dificuldade é que, para parte das observações, o evento ainda não aconteceu quando os dados são coletados: sabe-se só que o tempo é **maior** que o observado (ver [censura](#tempo-de-falha--tempo-de-censura-survival-time-censoring-time)). Por isso não dá para rodar uma regressão comum nos tempos observados; os métodos do capítulo aproveitam a informação parcial que a censura carrega.
- **Ferramentas do capítulo:** a [curva de Kaplan-Meier](#curva-de-kaplan-meier-kaplan-meier-estimator) para estimar a função de sobrevivência, o [teste log-rank](#teste-log-rank-log-rank-test) para comparar grupos e o [modelo de riscos proporcionais de Cox](#modelo-de-riscos-proporcionais-de-cox-cox-proportional-hazards-model) para incluir preditores. No Python, o laboratório do livro usa a biblioteca `lifelines` (`KaplanMeierFitter`, `CoxPHFitter`, `logrank_test`). O `statsmodels` tem suporte limitado (`SurvfuncRight`, `PHReg`) e o scikit-learn não tem nenhum: as perdas dele são de classificação ou de erro quadrático, não a verossimilhança parcial. Para árvores e florestas de sobrevivência, há o `scikit-survival`.
- **Quando se aplica:** sempre que o desfecho é um **tempo até um evento** que pode estar censurado. Prever o vencedor de uma eleição, por exemplo, não é: o desfecho é uma categoria, não um tempo.
- **Exemplos fora da medicina:** no varejo e nas assinaturas, o tempo até o cliente cancelar, com os clientes ainda ativos como censurados; no mercado, o tempo até uma ordem limitada ser executada, com as ordens canceladas antes disso como censuradas. Na engenharia, o tempo até a falha de uma peça (análise de confiabilidade), com as peças que ainda funcionam no fim do teste como censuradas.

### Tempo de falha × tempo de censura (*survival time*, *censoring time*)
Cada observação tem dois tempos. O **tempo de falha** (ou de sobrevivência) T é quando o evento acontece; o **tempo de censura** C é quando a observação sai do estudo sem o evento: o paciente se muda, o estudo acaba, o cliente ainda está ativo na data da extração. Só se observa o que vier primeiro, $Y = \min(T, C)$, e o **indicador de status** $\delta$: δ = 1 se o evento foi observado (T ≤ C), δ = 0 se a observação foi censurada. Uma observação censurada diz que T > Y, e só isso. Esse é o caso mais comum, a **censura à direita**.
- **Hipótese central, censura independente** (*independent censoring*): os métodos supõem que C é independente de T (dados os preditores). Quando isso falha, a censura é **informativa** (*informative censoring*): por exemplo, se os pacientes mais doentes abandonam o estudo antes, os que ficam parecem viver mais do que a população, e a sobrevivência sai superestimada. Essa hipótese não se testa com os dados; julga-se pelo modo como foram coletados.
- **Censura administrativa** (*administrative censoring*): a do fim do estudo com data marcada. O tempo de censura é conhecido para todos, inclusive para quem teve o evento, e só depende da data de entrada. É independente de T quando a data de entrada não muda o risco; se muda (pacientes que entraram cedo eram diferentes dos que entraram tarde), separa-se ou modela-se pela data de entrada.
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seções 1 e 2), o evento é o preço andar 10 pontos (WDO) ou 500 (WIN), e o fim do trecho de negociação censura: 12,03% e 15,69% das entradas do treino, quase todas da tarde. É censura administrativa que depende do horário, e o horário muda o tempo até o toque. Com a verdade conhecida (entradas com 120 minutos de observação e censura artificial), Kaplan-Meier estima S(60) em 0,274 com censura independente, contra 0,276 da verdade, e em 0,330 com censura informativa (WDO).

### Por que não descartar os censurados (*handling censored data*)
Duas saídas tentadoras e erradas: **jogar fora** as observações censuradas ou **tratar o tempo de censura como se fosse o do evento**. Descartar perde a informação de que aquelas observações sobreviveram pelo menos até C e enviesa a amostra para os tempos curtos, porque os tempos longos são justamente os mais censurados (quem dura muito tem mais chance de ainda estar no estudo quando ele acaba). Tratar C como tempo de evento encurta os tempos de propósito. Nos dois casos, a sobrevivência sai subestimada. Os métodos de sobrevivência usam cada observação censurada enquanto ela está sob observação e a retiram do grupo em risco quando sai.
- **Métodos convencionais também não servem como estão:** regressão linear, lasso, random forest ou boosting aplicados ao tempo observado, sem tratar a censura, tratam os censurados como eventos e dão estimativas enviesadas. Existem versões adaptadas: o Cox com lasso ou ridge, as árvores e florestas de sobrevivência (`scikit-survival`) e o boosting com perda de Cox (no XGBoost, `objective="survival:cox"`).
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 2), com censura artificial independente e a verdade conhecida, S(60) é de 0,276 no WDO; descartar as censuradas dá 0,066, tratar a censura como toque, 0,139, e Kaplan-Meier, 0,274.

### Curva de Kaplan-Meier (*Kaplan-Meier estimator*)
A estimativa da **função de sobrevivência** $S(t) = P(T > t)$, a probabilidade de passar do tempo t sem o evento, quando há censura. Ordenam-se os tempos em que houve evento, $d_1 < d_2 < \dots < d_K$; em cada um, $r_k$ é o número de observações **em risco** logo antes (ainda sem evento e ainda não censuradas) e $q_k$ é o número de eventos. A curva é

$\hat S(d_k) = \prod_{j=1}^{k} \frac{r_j - q_j}{r_j}$

A lógica é uma cadeia de probabilidades condicionais: sobreviver até $d_k$ é sobreviver até $d_{k-1}$ e, estando vivo ali, passar por $d_k$. Cada fator usa só quem estava sob observação naquele momento, então os censurados contam nos denominadores enquanto estão no estudo e simplesmente saem quando são censurados.
- **Como ler:** é uma escada que só desce nos tempos de evento; as censuras não derrubam a curva e costumam ser marcadas com tracinhos. A **mediana de sobrevivência** é o tempo em que a curva cruza 0,5. No fim da curva, com poucos em risco, cada degrau é grande e a estimativa fica imprecisa.
- **Como resumir: quantis, não a média.** O tempo médio de sobrevivência é a área sob a curva inteira, e muitas vezes ela não se estima: se ainda há pacientes vivos no fim do estudo, a curva estimada para acima de zero, e a área depende de como seria a cauda depois do último tempo observado, que os dados não mostram. Por isso resume-se com a **mediana** ou outro quantil, o tempo em que a curva cruza 1 − p. Um quantil também pode não existir, se a curva se estabiliza acima dele, mas isso é menos comum. Uma alternativa à média é a **média restrita** (*restricted mean survival time*), a área sob a curva até um horizonte fixo τ: o tempo médio sem evento nos primeiros τ meses (`lifelines.utils.restricted_mean_survival_time`).
- **Sem censura:** a curva vira a fração das observações com tempo maior que t, a [função de sobrevivência empírica](#cauda-longa-e-função-de-sobrevivência-heavy-tail-survival-function-ccdf) da microestrutura (lá definida com ≥, aqui com >).
- **No Python:** `lifelines.KaplanMeierFitter`, com `fit(durations, event_observed)`; `plot_survival_function()` desenha a curva com a banda de confiança, que vem da [fórmula de Greenwood](#fórmula-de-greenwood-greenwoods-formula).
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 3), o preço leva 33 minutos (mediana) para andar 10 pontos no WDO e 34 para andar 500 no WIN, no treino. No teste, o WDO ficou mais rápido: 18 minutos.

### Fórmula de Greenwood (*Greenwood's formula*)
A variância da [curva de Kaplan-Meier](#curva-de-kaplan-meier-kaplan-meier-estimator) num tempo t: $\widehat{\mathrm{Var}}\,\hat S(t) = \hat S(t)^2 \sum_{d_k \le t} \frac{q_k}{r_k (r_k - q_k)}$, com $q_k$ eventos e $r_k$ em risco em cada tempo de evento. É dela que saem as bandas de confiança que o `lifelines` desenha. Supõe observações independentes.
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 3), o erro-padrão de S(30) no treino do WDO é de 0,005 pela fórmula e de 0,049 pelo bootstrap por pregões. As 12 mil entradas de um ativo compartilham o caminho do preço dentro de cada pregão e não são 12 mil observações independentes.

### Teste log-rank (*log-rank test*)
Testa se dois grupos têm a mesma curva de sobrevivência. **H₀: as funções de sobrevivência dos dois grupos são iguais.** Em cada tempo de evento $d_k$, monta-se uma tabela 2 × 2 (grupo × morreu ou não): há $r_{1k}$ e $r_{2k}$ em risco nos grupos 1 e 2 e $q_k$ eventos no total, $q_{1k}$ deles no grupo 1. Se H₀ for verdadeira, os eventos se repartem entre os grupos na proporção de quem está em risco, e o esperado no grupo 1 é $E(q_{1k}) = q_k \, r_{1k}/r_k$. A estatística soma, em todos os tempos de evento, o observado menos o esperado e divide pelo desvio-padrão:

$W = \dfrac{\sum_k \left(q_{1k} - E(q_{1k})\right)}{\sqrt{\sum_k \mathrm{Var}(q_{1k})}}$

Com amostras grandes, W segue aproximadamente uma normal padrão sob H₀ (W² segue uma qui-quadrado com 1 grau de liberdade), e daí sai o [p-valor](#p-valor-p-value); com amostras pequenas, dá para obtê-lo por [permutação](#teste-de-permutação-permutation-test) dos rótulos dos grupos.
- **Por que funciona com censura:** cada tabela usa só quem estava em risco naquele momento, como a [curva de Kaplan-Meier](#curva-de-kaplan-meier-kaplan-meier-estimator).
- **Por que não um teste t:** o teste t compara as médias dos tempos, e com censura nem os tempos verdadeiros nem a média deles são conhecidos. Pela mesma razão, uma regressão (ridge, por exemplo) no tempo observado não serve. O log-rank foi feito para essa comparação.
- **Limitação:** dá o mesmo peso a todos os tempos de evento e tem mais poder quando um grupo tem risco maior o tempo todo. Se as curvas se cruzam, as diferenças de sinal oposto se cancelam e o teste pode não ver nada.
- **Ligação com o Cox:** com um único preditor binário (o grupo) e sem empates, o teste de escore do [modelo de Cox](#modelo-de-riscos-proporcionais-de-cox-cox-proportional-hazards-model) é exatamente o teste log-rank. O log-rank é um caso particular do Cox, que estende a comparação para vários preditores, contínuos inclusive.
- **Com empates:** a variância do log-rank em cada tempo é a da hipergeométrica, $\mathrm{Var}(q_{1k}) = q_k \frac{r_{1k}}{r_k}\left(1 - \frac{r_{1k}}{r_k}\right)\frac{r_k - q_k}{r_k - 1}$. O último fator corrige os empates (vale 1 quando $q_k = 1$). O teste de escore do Cox com a aproximação de Breslow tem o mesmo numerador e a variância sem esse fator, então dá um qui-quadrado um pouco menor quando há muitos eventos no mesmo tempo.
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 4), com o tempo em minutos inteiros, há muitos empates: para σ̂ acima da mediana no treino do WDO, o qui-quadrado do log-rank é de 3.566,76 e o do escore com Breslow, 3.496,95. A tendência dos últimos 30 minutos dá p-valor do log-rank abaixo de 0,0001 no treino do WDO e, com o erro-padrão robusto por pregão, p = 0,1974: o log-rank supõe entradas independentes.
- **No Python:** `lifelines.statistics.logrank_test(T_A, T_B, event_observed_A=..., event_observed_B=...)`.

### Função de risco (*hazard function*)
A taxa instantânea de evento no tempo t entre quem chegou até t sem o evento: $h(t) = \lim_{\Delta t \to 0} P(t < T \le t + \Delta t \mid T > t)/\Delta t$. Em tempo discreto, é a fração dos que estavam em risco no período t que tiveram o evento nele; no churn, a taxa de cancelamento no mês t entre os clientes que chegaram ativos ao mês t.
- **Ligação com a sobrevivência:** a densidade de T é $f(t) = h(t)\,S(t)$ (ter o evento em t é chegar vivo a t e ter o evento ali), e $S(t) = \exp\left(-\int_0^t h(u)\,du\right)$. Conhecer uma das três funções é conhecer as outras.
- **Formatos:** risco decrescente (quem sobrevive ao começo tende a durar, como o churn alto nos primeiros meses), crescente (desgaste) ou em banheira (alto no começo e no fim). Risco constante é a distribuição exponencial, sem memória (a versão discreta é a [distribuição geométrica](#distribuição-geométrica-geometric-distribution)).
- **Na verossimilhança:** uma observação com evento contribui com $f(y_i)$; uma censurada, com $S(y_i)$, a chance de ter passado de $y_i$. É assim que a censura entra na [máxima verossimilhança](#máxima-verossimilhança-maximum-likelihood).

### Modelo de riscos proporcionais de Cox (*Cox proportional hazards model*)
Um modelo para o risco em função dos preditores:

$h(t \mid x_i) = h_0(t) \exp\left(\sum_{j=1}^{p} x_{ij} \beta_j\right)$

O **risco basal** $h_0(t)$ é o risco de quem tem todos os x iguais a zero, e o modelo **não supõe nada sobre o formato dele**: pode ser qualquer curva no tempo. Não há intercepto, porque ele seria absorvido por $h_0(t)$.
- **A premissa: riscos proporcionais.** Aumentar $x_j$ em uma unidade, com os outros preditores fixos, **multiplica o risco por $e^{\beta_j}$, no mesmo fator em todos os tempos t**. A razão de riscos entre duas observações, $\exp\left(\sum_j (x_{ij} - x_{i'j})\beta_j\right)$, não depende de t: as curvas de risco de dois pacientes são proporcionais. É a única hipótese sobre a forma do risco; ela falha quando o efeito de um preditor muda com o tempo (um tratamento que ajuda no começo e deixa de ajudar depois). Além dela, vale a hipótese de [censura independente](#tempo-de-falha--tempo-de-censura-survival-time-censoring-time), comum a todos os métodos do capítulo.
- **Interpretação:** $e^{\beta_j}$ é a **razão de riscos** (*hazard ratio*), o análogo da [razão de chances](#chance-odds-log-da-chance-logit-e-razão-de-chances-odds-ratio) da logística. β > 0 aumenta o risco e encurta a sobrevivência; $e^{\beta_j} = 1{,}5$ quer dizer que cada unidade a mais de $x_j$ traz 50% mais risco, em qualquer momento.
- **Ajuste:** pela [verossimilhança parcial](#verossimilhança-parcial-partial-likelihood), em que o $h_0(t)$ se cancela e β se estima sem nunca especificá-lo.
- **Testes:** [Wald](#teste-de-wald-wald-test), [razão de verossimilhança](#teste-de-razão-de-verossimilhança-likelihood-ratio-test) e **escore**, que usa a inclinação da verossimilhança parcial em β = 0, sem precisar ajustar o modelo. **Com um único preditor binário e sem empates, o teste de escore é exatamente o [teste log-rank](#teste-log-rank-log-rank-test)**: o log-rank é um caso particular do modelo de Cox. Com empates, depende da aproximação usada (ver o teste log-rank).
- **Como verificar a premissa:** as curvas de Kaplan-Meier dos grupos não devem se cruzar, e as curvas de $\log(-\log \hat S(t))$ por grupo devem ser aproximadamente paralelas. No `lifelines`, `CoxPHFitter().fit(df, duration_col=..., event_col=...)`, `print_summary()` para os $e^{\beta}$ e `check_assumptions(df)` para os testes da premissa.
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 5), com o HAR da amplitude em log e o horário, a média das amplitudes dos últimos 30 minutos domina (β de 1,610 no WDO e 1,043 no WIN), e a soma dos três β das amplitudes (1,951 e 1,555) fica a 0,35 e 1,35 erro-padrão robusto de 2, a escala do [movimento browniano](#tempo-até-o-toque-e-movimento-browniano-first-passage-time-brownian-motion). Os riscos não são proporcionais: a distância vertical entre as curvas de log(−log S) dos terços alto e baixo de σ̂ cai de 3,753 em 5 minutos para 1,600 em 80 (WDO), e o browniano com σ̂ também prevê essa queda (de 5,898 para 1,511).

### Verossimilhança parcial (*partial likelihood*)
A função que o modelo de Cox maximiza para estimar β. Com $\eta_i = \sum_j x_{ij}\beta_j$:

$PL(\beta) = \prod_{i:\,\delta_i = 1} \dfrac{\exp(\eta_i)}{\sum_{i':\,y_{i'} \ge y_i} \exp(\eta_{i'})}$

Há um fator para cada **evento** observado. O denominador soma sobre o **conjunto de risco** de $y_i$, todos que ainda estavam sob observação naquele tempo. Cada fator é a probabilidade de que, dado que houve exatamente um evento em $y_i$, ele tenha sido com a observação i e não com outra do conjunto de risco: o $h_0(y_i)$ aparece em cima e embaixo e se cancela. É uma [softmax](#logística-multinomial-multinomial-logistic-regression-e-softmax) sobre o conjunto de risco.
- **Só a ordem importa:** a fórmula usa os tempos apenas para decidir quem está em cada conjunto de risco. Somar uma constante a todos os tempos, multiplicá-los por um número ou aplicar qualquer transformação crescente (como o log) não muda a ordem e, portanto, não muda a estimativa de β.
- **Como os censurados entram:** só nos denominadores, enquanto estão sob observação; nunca têm fator próprio. Uma observação censurada antes do primeiro tempo de falha não entra em nenhum conjunto de risco e não afeta a estimativa.
- **Censura e precisão:** quanto maior a proporção de censurados, menos fatores (eventos) a verossimilhança tem, menos informação ela carrega e **maior** fica o erro-padrão de $\hat\beta$.
- **Por que "parcial":** ela deixa de fora a parte da verossimilhança que dependeria de $h_0(t)$ e dos valores exatos dos tempos. Mesmo assim, maximiza-se como uma verossimilhança comum (Newton-Raphson), e os erros-padrão saem da curvatura dela; a perda de eficiência por ignorar essa parte costuma ser pequena.
- **Empates:** a fórmula supõe que não haja dois eventos no mesmo tempo. Com empates, usam-se aproximações (Breslow ou Efron; o `lifelines` usa a de Efron).

### Modelo de Cox: detalhes adicionais (*proportional hazards model, additional details*)
- **Sem intercepto:** um intercepto seria uma constante multiplicando o risco em todos os tempos, e isso é absorvido por $h_0(t)$.
- **Curvas de sobrevivência individuais:** a verossimilhança parcial dá β sem $h_0(t)$, mas, com β estimado, dá para estimar $h_0(t)$ (estimador de Breslow) e, com ele, a curva $\hat S(t \mid x)$ de uma observação qualquer. No `lifelines`, `baseline_hazard_` e `predict_survival_function(X)`.
- **Quando a premissa falha para uma variável categórica:** **estratifica-se** por ela. Cada estrato tem o seu próprio $h_0(t)$, de formato livre, e os β dos outros preditores são comuns a todos os estratos; perde-se o coeficiente da variável de estratificação. No `lifelines`, `fit(..., strata=[...])`.
- **Preditores que mudam no tempo:** o modelo aceita $x_{ij}(t)$, como o preço atual de uma assinatura ou a fase de um tratamento; em cada conjunto de risco, usa-se o valor do preditor naquele tempo. No `lifelines`, `CoxTimeVaryingFitter`.
- **Muitos preditores:** como na regressão, dá para penalizar a verossimilhança parcial com [ridge](#ridge-ridge-regression) ou [lasso](#lasso-least-absolute-shrinkage-and-selection-operator) e escolher λ por validação cruzada. No `lifelines`, `CoxPHFitter(penalizer=..., l1_ratio=...)`, que padroniza as colunas por dentro; o lasso usa uma aproximação suave do valor absoluto, e o otimizador pode não convergir com λ alto.
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 6), com as 48 features, a validação com minutos sorteados escolhe λ de 0,003 (WDO) e 0,001 (WIN), contra 0,1 e 0,003 com blocos de pregões, e promete um índice C de 0,7392 e 0,7536, acima do que o teste entrega (de 0,6984 a 0,7205 nos lassos).

### Avaliação de modelos de sobrevivência: índice C e deviance parcial (*C-index*, *partial likelihood deviance*)
As medidas usuais não funcionam. O erro de previsão $\sum (y_i - \hat y_i)^2$ e o R² precisam do $y_i$ verdadeiro, e, num conjunto de validação, parte dos $y_i$ está censurada: só se sabe que o tempo verdadeiro é maior. Além disso, o modelo de Cox não prevê um tempo: prevê um escore de risco relativo, $\hat\eta_i = \sum_j x_{ij}\hat\beta_j$, e não há uma previsão pontual $\hat y_i$ confiável para comparar.
- **Índice C de Harrell (*concordance index*):** o análogo da [AUC](#curva-roc-e-auc) para sobrevivência. Olham-se os pares de observações em que dá para saber quem falhou primeiro (a de tempo menor teve o evento, δ = 1) e conta-se a fração em que o modelo deu **risco maior a quem falhou primeiro**: $C = \frac{\sum_{i,i':\, y_i > y_{i'}} I(\hat\eta_{i'} > \hat\eta_i)\, \delta_{i'}}{\sum_{i,i':\, y_i > y_{i'}} \delta_{i'}}$. Como a AUC, vale 0,5 para um escore aleatório e 1 para uma ordenação perfeita; empates no escore costumam contar meio. Calculado num conjunto de teste, serve para comparar modelos.
- **Proporção da deviance explicada:** o análogo do R² (ver [R² fora da amostra](#r-fora-da-amostra-out-of-sample-r-mse-relativo)). A deviance é $-2 \log PL$, e mede-se quanto o modelo a reduz em relação ao modelo sem preditores (β = 0). A deviance da verossimilhança parcial também é o critério da validação cruzada para escolher o λ do Cox com ridge ou lasso.
- **No Python:** `lifelines.utils.concordance_index(tempos, escores, eventos)` espera escores em que **maior quer dizer sobreviver mais**; para o risco do Cox, passa-se o negativo (`-cph.predict_partial_hazard(df)`). Também há `cph.score(df, scoring_method="concordance_index")`.
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 6), o índice C no teste fica perto de 0,72 no WDO e 0,70 no WIN para todos os modelos com a amplitude, do Cox com o HAR aos lassos com 48 features. No WDO, a ordem do browniano (σ̂ ÷ distância), sem nenhum parâmetro ajustado aos tempos, é a melhor: 0,7224.

### Tempo até o toque e movimento browniano (*first passage time*, *Brownian motion*)
O **tempo até o toque** (ou de primeira passagem) é o primeiro instante em que o preço chega a uma distância d do ponto de partida, para cima ou para baixo: o tempo até uma posição bater um stop ou um alvo simétricos. Se o log do preço for um **movimento browniano** sem tendência, com volatilidade σ nos retornos de 1 minuto, a distribuição desse tempo é conhecida: ele vale $(d/\sigma)^2 \, T_1$ minutos, em que $T_1$ é o tempo do browniano padrão para sair de (−1, 1), com média 1 e mediana de cerca de 0,76.
- **A escala:** dobrar a distância multiplica o tempo por 4; dobrar a volatilidade o divide por 4. A média é $d^2/\sigma^2$ minutos.
- **A curva de sobrevivência:** $P(T > t) = P(T_1 > t\sigma^2/d^2)$, com $P(T_1 > u) = \frac{4}{\pi}\sum_{n \ge 0} \frac{(-1)^n}{2n+1} e^{-(2n+1)^2 \pi^2 u/8}$. A série converge rápido para u grande; para u pequeno, usa-se a soma de imagens, com a normal. No projeto, `sobrevivencia_browniano` em `src/sobrevivencia.py`.
- **Risco não proporcional:** o risco de toque começa perto de zero (o preço precisa de tempo para andar d) e se estabiliza em $\pi^2\sigma^2/(8d^2)$. Mudar σ muda a escala do tempo, e não multiplica o risco pelo mesmo fator em todo t: é um **modelo de tempo de falha acelerado** (*accelerated failure time*), não um modelo de Cox.
- **Simulação e ponte browniana** (*Brownian bridge*): um browniano simulado em passos discretos pode cruzar a distância e voltar entre dois pontos, e olhar só os pontos atrasa os toques. A ponte browniana, o browniano condicionado aos dois extremos de um passo, dá a chance desse cruzamento: $\exp(-2(b - x_0)(b - x_1)/v)$, com $x_0$ e $x_1$ os dois pontos, b a barreira e v a variância do passo. No projeto, `simular_toque_em_barras` em `src/sobrevivencia.py`.
- **Limitações:** o preço real tem tendência pequena, saltos, volatilidade que muda durante a espera e um tick mínimo; a fórmula usa a volatilidade como se fosse constante e conhecida.
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 7), com σ̂ do HAR da amplitude, ajustado para prever a volatilidade e não os tempos, a mediana do tempo até o toque por decil de σ̂ escala com σ̂ elevado a −2,175 (WDO) e −2,006 (WIN) no treino; o browniano dá −2. No teste do WDO, a probabilidade de tocar em até 30 minutos do browniano tem Brier de 0,1667, contra 0,1726 do Cox.

### Relógio de volatilidade e variação quadrática (*volatility clock*, *quadratic variation*, *time change*)
A **variação quadrática** de um caminho até o tempo t é o limite da soma dos quadrados dos seus incrementos em intervalos cada vez menores. Para o log do preço, estima-se pela **variância realizada**, a soma dos log-retornos ao quadrado (aqui, de 1 minuto). Um **martingal** (*martingale*) é um processo cuja melhor previsão do valor futuro é o valor atual: sem tendência previsível. O teorema de **Dambis, Dubins e Schwarz** diz que todo martingal contínuo é um movimento browniano com o relógio trocado: medido o tempo pela variação quadrática acumulada, e não pelo relógio, o caminho é um browniano padrão, qualquer que seja o padrão da volatilidade.
- **Para que serve:** separa o efeito da volatilidade do formato do caminho. No relógio de volatilidade, o tempo até o preço andar d tem a distribuição de $d^2 T_1$ (ver [tempo até o toque](#tempo-até-o-toque-e-movimento-browniano-first-passage-time-brownian-motion)) em qualquer regime; desvios dessa distribuição apontam saltos, tendência ou reversão.
- **Cuidados:** a soma de poucas dezenas de retornos ao quadrado é ruidosa, e medir em barras inclui o minuto inteiro do toque. A referência deve ser simulada com a mesma medição. É um diagnóstico, não uma previsão, porque usa a variância realizada depois do início da espera.
- **Ligação:** a mesma ideia está nas barras por volume ou por número de negócios, que medem o tempo pela atividade, e não pelo relógio.
- **Aqui:** no [cap. 11](notebooks/ch11_survival_analysis.ipynb) (seção 8), a mediana de z = variância realizada até o toque ÷ d² é de 0,82 no WDO no treino e no teste, contra 33 e 18 minutos no relógio comum, e as quatro medianas (dois ativos, dois períodos) ficam a no máximo 1,516 erro-padrão do browniano medido em barras. A exceção é a volatilidade prevista baixa no WIN: no 1º decil do treino, 0,62 (erro-padrão de 0,031), contra 0,77 da referência, um caminho mais direcional que o de um browniano.

## Aprendizado não supervisionado (ISLP cap. 12)

### Aprendizado não supervisionado (*unsupervised learning*)
Só há as features $X_1, \dots, X_p$, sem uma resposta Y para prever. O objetivo é descobrir estrutura nos dados: resumi-los em poucas dimensões para visualizar ([PCA](#análise-de-componentes-principais-principal-component-analysis-pca)) ou encontrar grupos de observações parecidas ([*clustering*](#agrupamento-clustering)). Exemplos: segmentar clientes pelo comportamento, agrupar ações que se movem juntas, resumir dezenas de taxas de juros em poucos fatores.
- **A dificuldade:** não há resposta certa para conferir. No aprendizado supervisionado, a validação cruzada diz se o modelo prevê bem; aqui não existe um Y de teste, e a avaliação é mais subjetiva. Por isso esses métodos costumam fazer parte da análise exploratória.
- **A fronteira é o problema, não a ferramenta:** o que define o aprendizado como supervisionado é haver um alvo para prever e conferir. A PCA é não supervisionada quando resume os dados, mas o [preenchimento de matrizes](#preenchimento-de-matrizes-matrix-completion) usa a mesma PCA para prever valores faltantes e é **supervisionado** (ver [PCA × preenchimento de matrizes](#pca-não-supervisionada--preenchimento-de-matrizes-supervisionado)).
- **Como pré-processamento:** o resultado pode alimentar um modelo supervisionado, como na [PCR](#regressão-em-componentes-principais-principal-components-regression-pcr), que usa as componentes principais como preditores; aí, sim, a escolha se faz por validação cruzada.

### Análise de componentes principais (*principal component analysis*, PCA)
Resume p variáveis correlacionadas em poucas combinações lineares que preservam o máximo possível da variação. Com as variáveis centradas (média zero), a **primeira componente principal** é a combinação $Z_1 = \phi_{11} X_1 + \phi_{21} X_2 + \dots + \phi_{p1} X_p$ de maior variância, com a restrição $\sum_j \phi_{j1}^2 = 1$. A **segunda** é a de maior variância entre as não correlacionadas com $Z_1$ (o que equivale a $\phi_2$ **ortogonal** a $\phi_1$), e assim por diante, até $\min(n - 1, p)$ componentes (ver [componentes seguintes e ortogonalidade](#componentes-principais-seguintes-e-ortogonalidade-orthogonality)).
- **Cargas e escores:** os $\phi_{jm}$ são as **cargas** (*loadings*), e o vetor $\phi_m$ é a direção da componente m no espaço das variáveis. Os valores $z_{im}$ de cada observação são os **escores** (*scores*).
- **Por que a restrição:** sem ela, a variância cresceria sem limite multiplicando as cargas por um número grande. Por isso a soma dos quadrados das cargas de cada componente é 1: (1, 1, 1, 1) e (1, −1, −1, −1) não podem ser cargas; (0,5; 0,5; 0,5; 0,5) pode.
- **Como se calcula:** as cargas são os autovetores da matriz de covariância das variáveis (de correlação, se padronizadas), e a variância de cada componente é o autovalor correspondente. É o resultado de maximizar $\phi^\top \Sigma \phi$ sujeito a $\|\phi\| = 1$ com um multiplicador de Lagrange. Na prática, sai da decomposição em valores singulares (SVD) da matriz de dados centrada.
- **Componente de tamanho:** quando todas as variáveis são positivamente correlacionadas (idade, altura, comprimento e largura de tartarugas), a primeira componente costuma ter todas as cargas com o mesmo sinal e de tamanho parecido, como (0,5; 0,5; 0,5; 0,5): mede o "tamanho" geral. As seguintes, com sinais misturados, medem contrastes, como (0,71; −0,71; 0; 0), que compara as duas primeiras variáveis.
- **Sinal arbitrário:** $\phi_m$ e $-\phi_m$ descrevem a mesma direção. Programas diferentes podem devolver sinais trocados, sem que nada mude na análise.
- **No scikit-learn:** `PCA(n_components=...)`; as cargas ficam em `components_` (uma componente por **linha**), os escores saem de `transform(X)`, e a fração de variância de cada componente, de `explained_variance_ratio_`. Com variáveis em unidades diferentes, use num `Pipeline` depois de um `StandardScaler`.
- **Incerteza das cargas:** refazer a PCA em reamostras bootstrap mostra quanto a PVE e as cargas variam. Para comparar direções sem o problema do sinal, usa-se o \|cos\| entre os vetores de cargas (o módulo do produto escalar), que vale 1 para a mesma direção.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 1), a 1ª componente das 48 features dos minutos é o nível de agitação, uma componente de tamanho, e se repete no teste (\|cos\| de 0,989 no WDO e 0,968 no WIN). O bootstrap com minutos sorteados dá um erro-padrão da PVE dela de 0,4261 ponto no WDO, contra 3,0517 com pregões inteiros. Na matriz dos pregões (seção 3), a 1ª componente é o nível do dia, com todas as cargas positivas.

### Componentes principais seguintes e ortogonalidade (*orthogonality*)
Depois da primeira, cada componente m é a combinação de maior variância entre as que têm $\|\phi_m\| = 1$ e são **ortogonais a todas as anteriores**: $\phi_m \cdot \phi_k = \sum_j \phi_{jm}\phi_{jk} = 0$ para todo k < m. A ortogonalidade das cargas faz os escores serem **não correlacionados**: cada componente captura uma parte da variação que as anteriores não captaram, sem repetir informação. As variâncias vêm em ordem decrescente (os autovalores ordenados), e o conjunto completo das cargas é uma base ortonormal: a PCA é uma rotação dos eixos para as direções de maior variação.
- **Como conferir:** cada vetor de cargas precisa ter soma dos quadrados igual a 1, e o produto escalar entre dois vetores de cargas diferentes precisa dar zero. (0,5; 0,5; 0,5; 0,5) e (0,71; 0,71; 0; 0) não podem ser a 1ª e a 2ª componentes: o produto escalar dá 0,5 · 0,71 + 0,5 · 0,71 = 0,71. Já (0,5; 0,5; 0,5; 0,5) e (0,5; 0,5; −0,5; −0,5) podem: dá 0,25 + 0,25 − 0,25 − 0,25 = 0.
- **Por que a 2ª costuma ser um contraste:** se a 1ª é uma componente de tamanho, com cargas iguais, ser ortogonal a ela é ter cargas que **somam zero**, ou seja, sinais misturados. Num teste com notas de matemática, física, leitura e vocabulário, a 1ª (0,5; 0,5; 0,5; 0,5) é proporcional à nota média (capacidade geral), e a 2ª (0,5; 0,5; −0,5; −0,5) é a diferença entre as provas quantitativas e as verbais. Com o sinal trocado, (−0,5; −0,5; 0,5; 0,5) é a mesma componente.
- **Ortogonal não basta:** (0,71; 0,71; 0; 0) e (0; 0; 0,71; 0,71) são ortogonais, mas a 1ª olharia só para duas provas e não seria uma capacidade geral. A interpretação vem de ler as cargas, não só de checar a ortogonalidade.

### Componentes principais como aproximação (*low-dimensional approximation*)
A outra leitura da PCA: as M primeiras componentes geram o subespaço de dimensão M **mais próximo** das observações, no sentido da distância euclidiana. A primeira carga é a reta que passa mais perto dos pontos; as duas primeiras, o plano mais próximo; e assim por diante. Cada observação pode ser aproximada por $x_{ij} \approx \sum_{m=1}^{M} z_{im}\,\phi_{jm}$, e, com $M = \min(n - 1, p)$, a aproximação é exata. Maximizar a variância capturada e minimizar o erro de aproximação são o mesmo problema. Essa aproximação é a base do [preenchimento de matrizes](#preenchimento-de-matrizes-matrix-completion).

### Escala das variáveis na PCA (*scaling*)
A PCA depende da escala das variáveis. Uma variável com variância muito maior que as outras domina a primeira componente só por causa da unidade de medida. No exemplo do livro (USArrests), os assaltos por 100 mil habitantes têm variância muito maior que as outras taxas de crime, e, sem padronizar, a primeira componente é praticamente só essa variável. Por isso costuma-se [padronizar](#padronização-standardization) cada variável para desvio-padrão 1 antes da PCA, o que equivale a fazer a PCA na matriz de correlação.
- **Quando não padronizar:** se todas as variáveis estão na mesma unidade e a diferença de variância é informativa (por exemplo, retornos diários de ativos, em que o ativo mais volátil deve pesar mais).
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 2), sem padronizar as 48 features, a 1ª componente é o relógio: minuto_ny e minuto, com variância de dezenas de milhares de minutos², ficam com 88,1% da variância no WDO e 78,0% no WIN. Na matriz dos pregões (seção 3), todas as colunas são o log da volatilidade, e a PCA é feita sem padronizar.

### Proporção da variância explicada (*proportion of variance explained*, PVE) e gráfico de cotovelo (*scree plot*)
Quanto da variação total dos dados cada componente captura. Com as variáveis centradas, a **variância total** é $\sum_j \frac{1}{n}\sum_i x_{ij}^2$, e a PVE da componente m é $\frac{\sum_i z_{im}^2}{\sum_j \sum_i x_{ij}^2}$. As PVE de todas as componentes somam 1, e a **PVE acumulada** das M primeiras é igual a $1 - \text{RSS}/\text{TSS}$ da [aproximação](#componentes-principais-como-aproximação-low-dimensional-approximation) com M componentes: um R² da reconstrução dos dados.
- **Como calcular:** a variância de cada componente é o quadrado do seu desvio-padrão; a PVE é cada variância dividida pela soma de todas. No R, `prcomp(X, scale=TRUE)$sdev^2`; no Python, `PCA().fit(X).explained_variance_ratio_`, e a PVE acumulada das cinco primeiras é `explained_variance_ratio_[:5].sum()`.
- **Quantas componentes usar:** não há resposta objetiva, porque não há Y para validar. O usual é o **gráfico de cotovelo** (*scree plot*), a PVE de cada componente contra m: escolhem-se as componentes até o ponto em que a curva dobra e as seguintes passam a acrescentar pouco. Se as componentes vão alimentar um modelo supervisionado, como na [PCR](#regressão-em-componentes-principais-principal-components-regression-pcr), o número se escolhe por validação cruzada.
- **Aqui:** no [cap. 6](notebooks/ch06_model_selection.ipynb) (seção 5), a 1ª componente das 45 features, o nível de agitação, explica de 24% a 25% da variância delas. No [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 1), com as 48 features, 27,5% (WDO) e 26,8% (WIN); o cotovelo dobra na 2ª componente, e chegar a 90% exige 23 e 22 componentes. Na seção 3, a [análise paralela](#análise-paralela-parallel-analysis) separa a estrutura do ruído nos pregões.

### Biplot
O gráfico padrão da PCA com duas componentes: cada observação vira um ponto nas coordenadas dos seus escores $(z_{i1}, z_{i2})$, e cada variável vira uma seta com as suas cargas $(\phi_{j1}, \phi_{j2})$. Setas que apontam para o mesmo lado indicam variáveis correlacionadas; uma observação na direção de uma seta tem valor alto naquela variável. No exemplo do livro (USArrests), as setas de assassinato, assalto e estupro apontam juntas, formando um eixo de criminalidade, e a de população urbana aponta para outro lado, formando um eixo de urbanização.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 1), as setas da agitação (amp_media_30, media_dia, log_negocios) apontam para a direita; as do retorno recente e do desequilíbrio (soma_ret_5, imbalance_5), para cima; a do retorno do outro ativo, para baixo; e a do minuto, para o lado oposto ao da agitação, que cai ao longo do dia.

### Análise paralela (*parallel analysis*)
Um critério objetivo para quantas componentes principais guardar (Horn, 1965). Embaralha-se cada variável entre as observações, de forma independente, e refaz-se a PCA. O embaralhamento mantém a variância de cada variável e destrói as correlações entre elas: é o que a PCA daria se não houvesse estrutura comum. Repetindo muitas vezes, guarda-se a componente m se a sua PVE passa do quantil de 95% (ou da média) da m-ésima PVE dos dados embaralhados.
- **Por que não comparar com uma fração fixa:** mesmo variáveis independentes têm autovalores desiguais na amostra, por acaso, e a 1ª componente de dados sem estrutura explica mais que a fração 1/p que caberia a cada variável. O nulo embaralhado diz quanto o acaso sozinho produz com aquele n e aquele p.
- **Ao lado do cotovelo:** o [gráfico de cotovelo](#proporção-da-variância-explicada-proportion-of-variance-explained-pve-e-gráfico-de-cotovelo-scree-plot) depende do olho; a análise paralela dá uma linha de corte.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 3), nos 21 pregões de treino × 19 meias horas, só a 1ª componente, o nível do dia, passa do nulo no WDO (52,6% contra 21,2%); no WIN, a 2ª fica no limite (18,4% contra 18,1%).

### Agrupamento (*clustering*)
Encontrar subgrupos nos dados: observações parecidas no mesmo grupo, diferentes em grupos distintos. Como na [PCA](#análise-de-componentes-principais-principal-component-analysis-pca), não há Y; a diferença é o alvo. A PCA procura poucas **direções** que resumem a variação das variáveis; o agrupamento procura **grupos** entre as observações. Exemplos: segmentar clientes pelo comportamento de uso, separar dias de mercado em regimes, agrupar ações que se movem juntas. Os dois métodos do livro são o [k-means](#k-means-k-means-clustering), em que se fixa o número de grupos K antes, e o [agrupamento hierárquico](#agrupamento-hierárquico-hierarchical-clustering), que monta uma árvore de grupos e deixa escolher K depois.
- **Decisões pequenas, consequências grandes:** padronizar ou não as variáveis, que medida de distância usar e quantos grupos pedir mudam bastante o resultado, e não há uma resposta certa para conferir. O livro recomenda testar várias escolhas e ver o que se mantém.
- **Os grupos podem não existir:** o algoritmo sempre devolve K grupos, mesmo em dados sem estrutura nenhuma, e força toda observação a entrar em algum, inclusive outliers. Vale checar se os grupos se repetem ao refazer o agrupamento em subamostras dos dados e tratar o resultado como ponto de partida para investigar, não como verdade (ver [validação de agrupamentos](#validação-de-agrupamentos-nulo-sem-grupos-e-estabilidade-cluster-validation-cluster-stability)).
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seções 5 a 7), não há "tipos de dia" nos 22 pregões de treino: nenhuma partição passa de um nulo sem grupos, e os grupos mudam com a reamostragem e com decisões pequenas.

### K-means (*K-means clustering*)
Divide as n observações em exatamente K grupos que não se sobrepõem, procurando a divisão em que a **variação dentro dos grupos** é a menor possível. Com a distância euclidiana ao quadrado, o objetivo é minimizar $\sum_{k=1}^{K} \frac{1}{|C_k|} \sum_{i, i' \in C_k} \sum_{j=1}^{p} (x_{ij} - x_{i'j})^2$, que é o mesmo que minimizar a soma das distâncias ao quadrado de cada observação ao **centroide** do seu grupo (o vetor das médias das p variáveis no grupo), multiplicada por 2.
- **O algoritmo:** (1) sorteia um grupo de 1 a K para cada observação; (2) repete até as atribuições pararem de mudar: (a) calcula o centroide de cada grupo; (b) leva cada observação para o grupo do centroide mais próximo. A cada passo, o objetivo nunca aumenta, e o algoritmo para quando as atribuições deixam de mudar.
- **Ótimo local:** testar todas as divisões possíveis é inviável. Na versão mais ingênua, que testa cada observação em cada um dos K grupos, são $K^n$ atribuições (cada uma das n observações tem K opções, de forma independente): com K = 3 e n = 100, cerca de $5 \times 10^{47}$. Descontando as que só trocam os nomes dos grupos, sobram ainda perto de $K^n/K!$. Essa explosão é o motivo de usar um [algoritmo guloso](#algoritmo-guloso-greedy-algorithm) como o k-means, que para no primeiro ponto em que nada mais melhora, e esse ponto depende do sorteio inicial. Por isso roda-se várias vezes, com sorteios diferentes, e fica-se com a solução de menor variação dentro dos grupos.
- **Escala importa:** as observações vão para o centroide mais próximo pela distância euclidiana, então uma variável em escala maior pesa mais. Dividir uma variável por 10 diminui o peso dela na distância e pode mudar os grupos. Com variáveis em unidades diferentes, [padronize](#padronização-standardization) antes, pelo mesmo motivo da [PCA](#escala-das-variáveis-na-pca-scaling) e do [KNN](#knn-k-vizinhos-mais-próximos-k-nearest-neighbors).
- **Rótulos arbitrários:** o "grupo 1" de uma rodada pode ser o "grupo 3" de outra; o que importa é quem fica junto de quem.
- **Formato dos grupos:** o k-means tende a achar grupos arredondados e de tamanhos parecidos, e outliers puxam os centroides.
- **No scikit-learn:** `KMeans(n_clusters=K, n_init=20, random_state=0)`; `labels_` dá o grupo de cada observação, `cluster_centers_` os centroides e `inertia_` a soma das distâncias ao quadrado aos centroides (o objetivo). O padrão atual, `n_init="auto"`, faz uma rodada só com a inicialização `k-means++`; o laboratório do livro usa `n_init=20`.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 5), com 22 pregões e 19 meias horas, 20 inícios param acima do melhor ótimo em 5 de 8 casos (K = 3 e 4), e uma rodada de um único início sorteado chega ao melhor em 0,0% a 4,5% das vezes. Com 200 inícios, o k-means chega ao mesmo ótimo que com 1.000.

### Escolha de K no k-means
Não há resposta objetiva, porque não há Y para validar. A variação dentro dos grupos (`inertia_`) **sempre cai** quando K aumenta, e chega a zero com K = n (cada observação no seu grupo), então ela não serve para escolher K, assim como o erro de treino não serve para escolher a flexibilidade. Dois recursos comuns:
- **Cotovelo:** a variação dentro dos grupos contra K; escolhe-se o ponto em que a curva dobra e os grupos seguintes passam a reduzir pouco.
- **Silhueta (*silhouette*):** para cada observação, compara a distância média aos colegas de grupo (a) com a distância média ao grupo vizinho mais próximo (b): $s = (b - a)/\max(a, b)$, de −1 a 1. A média alta indica grupos compactos e bem separados. No scikit-learn, `silhouette_score(X, labels)`.
- **Na prática:** a escolha também depende do uso. Uma segmentação de clientes com 4 grupos que a equipe consegue entender e acionar pode ser melhor que uma com 9 grupos estatisticamente um pouco mais compactos.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 5), a maior silhueta média dos pregões é de 0,481 (WIN, K = 2), com um grupo de só 2 pregões; a variação dentro dos grupos cai sem cotovelo. Silhueta alta com um grupo minúsculo indica um outlier isolado, não um tipo.

### Índice de Rand ajustado (*adjusted Rand index*, ARI)
Mede a concordância entre duas partições das mesmas n observações, sem depender dos nomes dos grupos. O **índice de Rand** é a fração dos n(n − 1)/2 pares de observações em que as duas partições concordam: as duas põem o par no mesmo grupo, ou as duas o separam. O **ajustado** (Hubert e Arabie, 1985) desconta o valor esperado ao acaso com os tamanhos dos grupos fixos: vale 1 com partições idênticas, fica perto de 0 com partições independentes e pode ser negativo.
- **Para que serve:** comparar um agrupamento com rótulos conhecidos (validação externa), dois agrupamentos dos mesmos dados (k-means × hierárquico) ou o mesmo agrupamento em reamostras (estabilidade).
- **Teste de permutação:** permutar os rótulos de uma das partições mantém os tamanhos dos grupos e dá a distribuição do ARI sem associação. Com n pequeno, o ARI assume poucos valores, e os empates contam no p.
- **No scikit-learn:** `adjusted_rand_score(rotulos_a, rotulos_b)`.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb), o ARI compara os grupos de pregões com a divisão outubro × novembro (seções 5 a 7) e mede se os grupos de minutos se repetem entre metades da amostra (seção 8).

### Validação de agrupamentos: nulo sem grupos e estabilidade (*cluster validation*, *cluster stability*)
O livro alerta que o agrupamento sempre devolve K grupos e recomenda conferir. Quatro cuidados comuns:
- **Um nulo sem grupos:** gerar dados sem grupos, mas com as mesmas médias e correlações (uma única normal multivariada com a média e a covariância dos dados), rodar o mesmo algoritmo e comparar quanto ele separa os dois conjuntos, por exemplo pela variação dentro dos grupos dividida pela total. Se os dados reais não ficam bem mais separados que os do nulo, os grupos são cortes num contínuo. É a ideia do SigClust (Liu et al., 2008); a estatística gap (Tibshirani, Walther e Hastie, 2001) faz o mesmo com um nulo uniforme.
- **Estabilidade:** refazer o agrupamento em reamostras ou em metades dos dados e medir, pelo [ARI](#índice-de-rand-ajustado-adjusted-rand-index-ari), se as mesmas observações continuam juntas. Com dados encadeados no tempo, as metades precisam ser de blocos inteiros (dias): metades de observações sorteadas compartilham os mesmos dias e repetem os grupos por construção.
- **Validação externa:** associar os grupos a uma variável que não entrou no agrupamento, como a sobrevivência nos [subtipos de câncer de mama](#aplicação-subtipos-de-câncer-de-mama-breast-cancer-subtypes).
- **Escolhas feitas antes de olhar:** com muitas combinações possíveis (K, distância, ligação, padronização, janela), alguma acaba se associando a qualquer rótulo. A validação vale para a escolha feita antes de ver o resultado (ver [testes múltiplos](#testes-múltiplos-e-correção-de-bonferroni-multiple-testing-bonferroni-correction)).
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 7), nenhuma partição dos pregões passa do nulo gaussiano (p de 0,505 a 1,000), e, no WIN, o ARI com a divisão outubro × novembro vai de −0,006 a 0,601 conforme a variação. Nos minutos (seção 8), os grupos se repetem com ARI de 0,858 entre metades de minutos sorteados e de 0,120 entre metades de pregões (WDO, K = 2). Com janelas de 1 hora, menos ruidosas (seção 10), ainda nenhuma partição passa do nulo (p de 0,390 a 1,000), e o teste não veria uma diferença do tamanho da de outubro × novembro (ver [poder de um teste](#poder-de-um-teste-e-erros-tipo-i-e-ii-statistical-power-type-i-e-type-ii-error)).

### Confiabilidade por metades e fórmula de Spearman-Brown (*split-half reliability*, *Spearman-Brown formula*)
Quanto de uma medida é sinal e quanto é ruído de medição. Mede-se a mesma coisa duas vezes, de forma independente, com metades dos dados (as questões pares e as ímpares de uma prova; os retornos dos minutos pares e os dos ímpares de uma janela), e calcula-se a correlação ρ entre as duas metades ao longo das observações. Cada metade tem só metade da informação; a **fórmula de Spearman-Brown** leva a correlação para a medida inteira: confiabilidade = 2ρ/(1 + ρ). A confiabilidade é a fração da variância da medida que vem de diferenças reais entre as observações, e 1 − confiabilidade é a fração de ruído.
- **Por que importa:** o ruído de medição é variância que nenhum método explica. Ele limita a correlação da medida com qualquer outra variável e, numa [PCA](#análise-de-componentes-principais-principal-component-analysis-pca) ou num [agrupamento](#agrupamento-clustering), entra como variação sem estrutura, que dilui os padrões verdadeiros.
- **Médias são mais confiáveis que as partes:** somar várias medidas com erros independentes cancela parte do erro, e a confiabilidade da soma é maior que a de cada parte (é a mesma fórmula, generalizada para k partes).
- **Hipótese:** as duas metades medem a mesma coisa com erros independentes. Se os erros de uma metade se correlacionam com os da outra, a confiabilidade sai alta demais.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 10), com o log da volatilidade de cada meia hora de cada pregão medido com os minutos pares e com os ímpares, o nível do dia tem confiabilidade de 0,984 no WDO e 0,982 no WIN; a forma (cada janela menos a média do dia), mediana de 0,635 e 0,608, ou seja, 36,547% e 39,171% de ruído. Com janelas de 1 hora, a forma sobe para 0,806 e 0,759. O nível é a média de 19 janelas, e os erros se cancelam; cada janela, sozinha, não.

### Agrupamento hierárquico (*hierarchical clustering*)
Uma alternativa ao k-means que não exige fixar K antes. Na versão aglomerativa (de baixo para cima), cada observação começa como um grupo próprio; calculam-se as $n(n-1)/2$ dissimilaridades entre pares, e, a cada passo, os dois grupos mais parecidos se fundem, até sobrar um só. O registro dessas fusões é o [dendrograma](#dendrograma-dendrogram), e cortá-lo numa altura dá os grupos para qualquer K.
- **A hipótese da hierarquia:** os grupos com K grupos estão aninhados nos grupos com K − 1: cada grupo de um nível é a união de grupos do nível abaixo. Isso nem sempre vale. No exemplo do livro, num grupo de pessoas de três nacionalidades, homens e mulheres, a melhor divisão em 2 pode ser por sexo e a melhor em 3, por nacionalidade, e essas divisões não se encaixam uma na outra. Nesses casos, o k-means com o K certo pode dar grupos melhores.
- **Duas escolhas que mudam tudo:** a [ligação](#ligação-linkage-completa-simples-média-e-centroide), que define a distância entre grupos, e a [medida de dissimilaridade](#medida-de-dissimilaridade-dissimilarity-euclidiana--correlação), que define a distância entre observações.
- **No Python:** `scipy.cluster.hierarchy.linkage(X, method="complete")` monta as fusões, `dendrogram(...)` desenha e `cut_tree(Z, n_clusters=K)` (ou `height=...`) corta; no scikit-learn, `AgglomerativeClustering(n_clusters=K, linkage="complete")`. O laboratório do livro usa `AgglomerativeClustering(distance_threshold=0, n_clusters=None)` para obter a árvore inteira e `ISLP.cluster.compute_linkage` para desenhá-la.

### Dendrograma (*dendrogram*)
A árvore que registra as fusões do agrupamento hierárquico. As folhas, embaixo, são as observações; cada fusão é uma junção, desenhada na altura da dissimilaridade entre os dois grupos que se fundiram.
- **Como ler:** a semelhança entre duas observações é dada pela **altura em que os ramos delas se encontram pela primeira vez**: quanto mais baixa a junção, mais parecidas. A proximidade **horizontal** não quer dizer nada: os dois ramos de cada junção podem trocar de lado sem mudar a árvore, então duas folhas vizinhas no desenho podem ser muito diferentes.
- **Cortar a árvore:** uma linha horizontal na altura t mantém as junções abaixo de t e desfaz as de cima; os ramos que sobram são os grupos. Baixar o corte desfaz mais junções e dá **mais grupos, nunca menos**; se nenhuma junção é atravessada, o número de grupos não muda. Um único dendrograma serve para qualquer número de grupos, de 1 a n.
- **Inversões:** com a ligação pelo centroide, uma fusão pode acontecer numa altura menor que a de fusões anteriores, e a árvore fica difícil de ler e de cortar. Com as ligações completa, simples e média, as alturas só crescem e o corte se comporta como acima.

### Ligação (*linkage*): completa, simples, média e centroide
A regra que define a dissimilaridade entre dois **grupos**, a partir das dissimilaridades entre as observações deles:
- **Completa:** a **maior** distância entre uma observação de um grupo e uma do outro.
- **Simples:** a **menor** dessas distâncias. Tende a produzir grupos alongados, em corrente, que vão agregando uma observação de cada vez.
- **Média:** a média de todas as distâncias entre pares dos dois grupos.
- **Centroide:** a distância entre os centroides dos dois grupos. Pode gerar [inversões](#dendrograma-dendrogram) no dendrograma.

As ligações completa e média costumam dar dendrogramas mais equilibrados e são as preferidas na prática. Os mesmos dados podem gerar árvores bem diferentes conforme a ligação.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 6), nos pregões, as ligações simples e média fazem correntes: cortadas em 3 grupos, 7 de 8 árvores dão 20 + 1 + 1. A completa dá grupos mais equilibrados, diferentes para cada distância.

### Medida de dissimilaridade (*dissimilarity*): euclidiana × correlação
O que significa duas observações serem parecidas. A **distância euclidiana** junta observações com valores próximos em todas as variáveis. A **distância por correlação** junta observações cujos perfis sobem e descem juntos, mesmo que em níveis muito diferentes: duas observações são próximas se a correlação entre os vetores das suas variáveis é alta.
- **Exemplo do livro (compras num site):** com a distância euclidiana, os clientes que compram pouco ficam juntos, por terem vetores de compras perto de zero; com a correlação, ficam juntos os clientes com as mesmas preferências, comprem pouco ou muito.
- **Escala:** como no [k-means](#k-means-k-means-clustering), a variável em escala maior domina a distância. No mesmo exemplo, meias são compradas em quantidade muito maior que computadores e dominariam a distância euclidiana; [padronizar](#padronização-standardization) cada item dá a eles o mesmo peso. Se a diferença de escala tem significado, como o gasto em reais, pode fazer sentido não padronizar.
- **No mercado:** para agrupar ações pelos movimentos, a distância por correlação dos retornos é a escolha natural, porque o que interessa é andar junto, não ter o mesmo nível de preço.
- **Correlação no k-means:** o k-means só usa a distância euclidiana, mas, depois de centrar cada observação (linha) e dividi-la pelo seu desvio-padrão, a distância euclidiana ao quadrado entre duas delas é 2p(1 − correlação). O k-means nessa representação agrupa pela correlação.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seções 5 e 6), a representação "só a forma" dos pregões (o log da volatilidade de cada meia hora, centrado e padronizado em cada pregão) tira o nível do dia e agrupa pela forma da curva.

### Preenchimento de matrizes (*matrix completion*)
Prever as entradas que faltam numa matriz de dados usando as que existem. A ideia é supor que a matriz é aproximadamente de **posto baixo**, ou seja, bem descrita por poucas [componentes principais](#componentes-principais-como-aproximação-low-dimensional-approximation): $x_{ij} \approx \sum_{m=1}^{M} a_{im} b_{jm}$, com M pequeno. Os $a_{im}$ resumem a linha i (a observação), e os $b_{jm}$, a coluna j (a variável). Se o padrão vale nas entradas observadas, ele serve para estimar as que faltam.
- **O algoritmo do livro (iterativo):** (1) preenche cada valor faltante com a média da sua coluna; (2) repete: (a) faz a PCA da matriz completa e guarda as M primeiras componentes; (b) troca **só** os valores faltantes pela aproximação $\sum_m \hat a_{im} \hat b_{jm}$; (c) calcula o erro da aproximação nas entradas **observadas**; (3) para quando esse erro deixa de cair. Os valores observados nunca são alterados; a cada volta, os faltantes ficam mais coerentes com o padrão das colunas.
- **Por que não só a média da coluna:** a média ignora o que a própria linha diz. Se um estado tem taxas altas de dois crimes, a aproximação de posto baixo puxa o terceiro, que falta, para cima também; a média da coluna não.
- **Escolha de M:** como há um alvo, dá para esconder algumas entradas observadas, preencher e comparar com o valor verdadeiro, e escolher M pelo menor erro: uma validação comum de aprendizado supervisionado.
- **Hipótese:** os valores precisam faltar [ao acaso](#dados-faltantes-ao-acaso-missing-at-random).
- **No Python:** o laboratório do livro escreve o algoritmo à mão, com a decomposição em valores singulares (`np.linalg.svd`) para obter a aproximação de posto M.
- **M grande sobreajusta:** o algoritmo do livro impõe o posto sem encolher as componentes. Quando uma linha tem poucas entradas observadas, os escores das M componentes saem de poucos números, e a previsão das faltantes fica instável. As versões com encolhimento dos valores singulares (*soft-impute*; Mazumder, Hastie e Tibshirani, 2010) existem para isso.
- **A validação imita a falta real:** esconder entradas sorteadas deixa à vista as vizinhas da mesma linha; se, no uso, falta um bloco inteiro (o resto do dia, os filmes de um gênero), a validação precisa esconder blocos.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 4), às 12h, o posto 1 prevê a volatilidade da tarde a partir da manhã e dos pregões anteriores. As entradas sorteadas prometem um erro de 0,0812 no WDO; as tardes inteiras, 0,1350; o teste entrega 0,1329. Com M = 2 e 3, o erro dispara. Repetida a cada hora, das 10h às 16h (seção 12), a previsão do resto do dia pelo posto 1 fica atrás do [HAR das janelas](#modelo-har-heterogeneous-autoregressive), que usa só o desvio da última meia hora e o desvio médio do dia: R² médio de 17,89% contra 29,85% no WDO.

### PCA (não supervisionada) × preenchimento de matrizes (supervisionado)
A mesma ferramenta, a PCA, aparece em dois problemas de naturezas diferentes:
- **PCA para resumir os dados: não supervisionada.** Não há nada para prever; o objetivo é descrever a estrutura das variáveis em poucas dimensões, e não existe um valor verdadeiro para conferir o resultado.
- **Preenchimento de matrizes: supervisionado.** Há um alvo, o valor de cada entrada, observado em parte da matriz. Em linhas gerais, os índices da linha (quem) e da coluna (qual variável) fazem o papel de features, as entradas observadas são o treino, e as faltantes são as que se quer prever. Dá para medir o erro escondendo entradas conhecidas, e é isso que se usa para escolher M.

A regra geral: o que define o aprendizado como supervisionado ou não é o **problema** (existe um alvo para prever e conferir?), não o algoritmo usado para resolvê-lo.

### Dados faltantes ao acaso (*missing at random*)
A hipótese de que o fato de um valor estar faltando não carrega informação sobre o próprio valor. O peso de um paciente que faltou porque a balança quebrou é faltante ao acaso; o de quem não foi pesado por ser pesado demais para a balança não é, e preencher esse valor com o padrão dos outros o subestimaria. Os métodos de preenchimento, inclusive o de matrizes, só funcionam bem quando a hipótese vale. Ela não se testa com os dados; julga-se pelo modo como foram coletados, como a [censura independente](#tempo-de-falha--tempo-de-censura-survival-time-censoring-time) na análise de sobrevivência.
- **Os nomes de Rubin (1976):** a literatura de dados faltantes separa três casos. **Completamente ao acaso** (*missing completely at random*, MCAR): a falta não depende de nada, como a balança quebrada. **Ao acaso** (*missing at random*, MAR), no sentido técnico: a falta pode depender de variáveis observadas, mas não do próprio valor, dado o que se observou. **Não ao acaso** (*missing not at random*, MNAR): depende do próprio valor, como o paciente pesado demais. O livro usa "ao acaso" em sentido amplo, para os dois primeiros casos.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 4), as três janelas vazias da abertura de 26/10, o pregão depois do 2º turno da eleição, faltam porque o preço não se formou: a falta é justamente o evento extremo, e não ao acaso. O preenchimento de posto 1 responde a uma pergunta hipotética e serve só para manter o pregão no agrupamento.

### Sistemas de recomendação (*recommender systems*)
A aplicação mais conhecida do preenchimento de matrizes. Numa matriz de clientes × filmes (como a da Netflix), cada cliente avaliou uma fração mínima dos títulos, e quase toda a matriz está vazia. Com o modelo de posto baixo, $\sum_m a_{im} b_{jm}$, os $b_{jm}$ descrevem o perfil de cada filme (quanto ele tem de cada "gênero" latente), e os $a_{im}$, o gosto de cada cliente por esses gêneros; a nota prevista para um filme que o cliente não viu combina os dois, e os filmes com as maiores notas previstas viram recomendações.
- **Cuidado com a hipótese:** num sistema de recomendação, a falta não é ao acaso: as pessoas assistem e avaliam o que esperam gostar.

### Mapa de calor com agrupamento hierárquico (*clustered heatmap*)
Uma forma de ver uma matriz de dados inteira de uma vez: cada célula vira uma cor conforme o valor (nos dados de expressão gênica, vermelho para acima da mediana e verde para abaixo). O truque está na ordem. Faz-se um [agrupamento hierárquico](#agrupamento-hierárquico-hierarchical-clustering) das linhas e outro das colunas, separadamente, e reordenam-se as duas pela ordem das folhas dos [dendrogramas](#dendrograma-dendrogram), que ficam desenhados nas margens. Linhas e colunas parecidas ficam vizinhas, e a estrutura aparece como blocos de cor.
- **O que depende do agrupamento e o que não depende:** a **ordem das linhas e das colunas** vem dos dendrogramas; a **cor de cada célula** vem só do valor medido. Sem o agrupamento, as mesmas cores, em ordem arbitrária, pareceriam ruído.
- **Uma ordem entre muitas:** como cada junção do dendrograma pode trocar os ramos de lado, há muitas ordens compatíveis com a mesma árvore; o software escolhe uma.
- **No Python:** `seaborn.clustermap(dados, method="average", metric="correlation")` faz os dois agrupamentos e desenha o mapa com os dendrogramas.
- **Aqui:** no [cap. 12](notebooks/ch12_unsupervised_learning.ipynb) (seção 6), o mapa da forma de cada pregão (o log da volatilidade menos a média do dia), montado com o `scipy` e o `matplotlib`. A abertura às 9h fica acima da média em quase todos os pregões, e não aparecem blocos de pregões com a mesma forma.

### Aplicação: subtipos de câncer de mama (*breast cancer subtypes*)
O exemplo clássico de agrupamento não supervisionado com consequência prática, apresentado nas aulas do curso (Perou et al., 2000; Sørlie et al., 2001). Mediu-se a expressão de centenas de genes em dezenas de tumores de mama, e fez-se um [mapa de calor com agrupamento hierárquico](#mapa-de-calor-com-agrupamento-hierárquico-clustered-heatmap) nos dois sentidos, com a [distância por correlação](#medida-de-dissimilaridade-dissimilarity-euclidiana--correlação), o padrão em expressão gênica.
- **Nas colunas (tumores):** o dendrograma separou os tumores em cinco grupos, hoje chamados de **subtipos moleculares**: luminal A, luminal B, ERBB2+ (HER2), basal e semelhante ao tecido normal.
- **Nas linhas (genes):** os blocos de genes (painéis C a G da figura) mostram o que caracteriza cada subtipo, como o grupo do gene ERBB2, muito expresso nos tumores ERBB2+, e o dos genes ligados ao receptor de estrogênio, alto nos luminais.
- **A validação veio de fora:** a sobrevivência dos pacientes não entrou no agrupamento, e, mesmo assim, as [curvas de sobrevivência](#curva-de-kaplan-meier-kaplan-meier-estimator) dos subtipos se mostraram diferentes, com prognóstico pior para os tumores basais e ERBB2+. É o que dá credibilidade a grupos achados sem supervisão: eles [podem não existir](#agrupamento-clustering), mas, quando se associam a um desfecho que não foi usado para formá-los, provavelmente são reais. Os subtipos viraram base de classificadores usados na clínica.

### Variáveis latentes (*latent variables*) e regressão nas componentes
Variáveis não observadas que movem tanto as features quanto a resposta. Quando as p features são versões ruidosas de umas poucas variáveis latentes (vários indicadores medindo a mesma "capacidade", várias taxas de juros movidas pelo mesmo nível e pela mesma inclinação da curva), as primeiras componentes principais capturam essas latentes, e o resto da variação é sobretudo ruído. Regredir y nas primeiras componentes, a [PCR](#regressão-em-componentes-principais-principal-components-regression-pcr), estima poucos coeficientes em vez de p e corta a variância.
- **O exercício do curso (n = 300, p = 200):** as cinco primeiras componentes explicam cerca de 35% da variância das 200 features. Mesmo assim, a regressão de y nessas cinco componentes erra muito menos no teste (MSE ≈ 0,99) que os mínimos quadrados em todas as 200 features (MSE ≈ 3,66). Com p perto de n, os mínimos quadrados têm variância enorme (ver [alta dimensão](#alta-dimensão-high-dimensional-data-p--n)); as cinco componentes eram justamente as latentes que moviam y.
- **Nem sempre é assim:** a PCR aposta que as direções de maior variância de X são as que importam para y, e escolhe as componentes sem olhar para y. Se o sinal estiver numa direção de pouca variância, a PCR o descarta; os [mínimos quadrados parciais](#mínimos-quadrados-parciais-partial-least-squares-pls) ou o [lasso](#lasso-least-absolute-shrinkage-and-selection-operator) podem ir melhor.
- **PCA com os X de teste:** no exercício, a PCA foi feita com os X de treino e de teste empilhados. Como não usa y, não vaza a resposta, mas pressupõe ter os X de teste em mãos na hora do ajuste. Para uma avaliação que imite o uso real, a PCA entra num `Pipeline` e é ajustada só no treino.

## Testes múltiplos (ISLP cap. 13)

### Teste de hipótese: os quatro passos (*hypothesis test*)
O roteiro que o capítulo revisa antes de tratar de muitos testes ao mesmo tempo:
1. **Definir as hipóteses.** A **nula** H₀ é o estado padrão, em geral "não há efeito" (as duas médias são iguais, o coeficiente é zero); a **alternativa** Hₐ é o que se quer mostrar.
2. **Construir uma estatística de teste** T, que mede quanto os dados se afastam de H₀. Para comparar as médias de dois grupos, o t de duas amostras: $T = \frac{\hat\mu_1 - \hat\mu_2}{s\sqrt{1/n_1 + 1/n_2}}$, com s o desvio-padrão combinado.
3. **Calcular o [p-valor](#p-valor-p-value)** a partir da **distribuição nula**, a distribuição de T se H₀ fosse verdadeira. Ela pode vir da teoria (normal, t) ou de reamostragem, como no [teste de permutação](#teste-de-permutação-permutation-test).
4. **Decidir:** rejeita-se H₀ se o p-valor for menor que o nível α escolhido antes (como 0,05).
- **A assimetria:** não rejeitar H₀ não é aceitá-la. Pode faltar [poder](#poder-de-um-teste-e-erros-tipo-i-e-ii-statistical-power-type-i-e-type-ii-error) ao teste para ver um efeito que existe.
- **O problema do capítulo:** com um teste, α controla a chance de um falso positivo. Com muitos, falsos positivos passam a ser quase certos, e é preciso controlar outra coisa (ver [testes múltiplos e Bonferroni](#testes-múltiplos-e-correção-de-bonferroni-multiple-testing-bonferroni-correction)).
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 1), a reversão de 1 minuto do WDO, escolhida antes do capítulo: seguir o retorno do último minuto perde 65,74 bps por pregão no treino, com t de −3,9085 nos 22 resultados diários (p de 0,0008).

### O desafio dos testes múltiplos: p-valores baixos por sorte (*multiple testing problem*)
Com um teste, um p-valor de 0,002 é forte evidência contra H₀. Com muitos, p-valores baixos aparecem **por acaso**, mesmo que todas as hipóteses nulas sejam verdadeiras. Se m hipóteses nulas verdadeiras são testadas, cada uma com nível α, esperam-se **α·m rejeições**, todas falsas: com α = 0,05 e m = 1.000, cerca de 50 "descobertas" sem efeito nenhum por trás.
- **As moedas do livro:** jogam-se 1.024 moedas honestas 10 vezes cada. Para uma moeda só, dar 10 coroas seguidas é muito improvável (p-valor ≈ 0,002, contando os dois extremos). Mas, entre 1.024 moedas, espera-se que uma dê 10 coroas (1.024 × 1/1.024 = 1). Concluir que essa moeda é viciada seria um erro.
- **O corretor do livro:** um corretor quer convencer 1.024 clientes em potencial de que acerta se uma ação vai subir ou cair em cada um dos próximos 10 dias. Há 2¹⁰ = 1.024 sequências possíveis de altas e baixas, e ele manda a cada cliente uma sequência diferente. A maioria vê previsões que não passam do acaso, mas um cliente recebeu exatamente a sequência certa: 10 acertos seguidos. Ele acha que encontrou um gênio, mas foi só seleção. A variante em que o corretor manda metade dos palpites para cada lado e, a cada dia, continua só com quem recebeu o certo chega ao mesmo cliente.
- **No mercado:** testar centenas de sinais ou fatores e divulgar os que deram p < 0,05 é o mesmo problema. Por isso Harvey, Liu e Zhu (2016) propõem exigir |t| > 3 para um fator novo, em vez de 2. Neste projeto, os 18 testes do notebook 00 mostram falsos positivos mudando de lugar conforme a amostra cresce (ver [testes múltiplos e Bonferroni](#testes-múltiplos-e-correção-de-bonferroni-multiple-testing-bonferroni-correction)).
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 2), entre 136 regras de negociação, 18 têm p < 5% nos dados. Nos placebos, em que os sinais de um pregão encontram os retornos de outro e nenhuma regra funciona, são 6,31 em média, e em 0,931 deles pelo menos uma regra passa.

### Taxa de erro da família de testes (*family-wise error rate*, FWER)
**Definição:** a FWER é a **probabilidade de rejeitar erroneamente pelo menos uma hipótese nula verdadeira** entre as m testadas, ou seja, de cometer pelo menos um falso positivo. Não é uma fração de hipóteses, nem a chance de deixar de rejeitar uma nula falsa.

Os resultados de m testes se resumem numa tabela:

| | H₀ verdadeira | H₀ falsa | Total |
|---|---|---|---|
| **Rejeitada** | V (falsos positivos, erro tipo I) | S (descobertas verdadeiras) | R |
| **Não rejeitada** | U (acertos) | W (falsos negativos, erro tipo II) | m − R |
| **Total** | m₀ | m − m₀ | m |

Um **falso positivo** é uma hipótese nula **verdadeira que rejeitamos**; um **falso negativo**, uma nula **falsa que não rejeitamos**. Só R se observa; V, S, U, W e m₀ dependem de saber quais nulas são verdadeiras. Na notação da tabela, $\text{FWER} = P(V \ge 1)$.
- **A FWER depende da dependência entre os testes.** Suponha que todas as m nulas sejam verdadeiras e que cada uma seja testada no nível α. A FWER vai de um extremo a outro conforme a dependência:
  - **testes idênticos** (o mesmo teste repetido m vezes): ou todos erram, ou nenhum, e a FWER é α;
  - **testes independentes:** $\text{FWER} = 1 - P(V = 0) = 1 - (1 - \alpha)^m$, que cresce rápido com m. Com α = 0,05: 40% com m = 10, 92% com m = 50 e mais de 99% com m = 100;
  - **qualquer dependência:** a FWER nunca passa de $\min(1, m\alpha)$, pela desigualdade da união, e é esse limite que o Bonferroni usa.
- **Sem saber a dependência, não dá para calcular a FWER.** Testando 1.000 hipóteses e rejeitando quando p < 0,01: se os testes forem independentes e as nulas verdadeiras, a FWER é $1 - 0{,}99^{1000} \approx 0{,}99996$; se forem 1.000 cópias do mesmo teste, é 0,01. Sem a dependência, a resposta certa é "não há informação suficiente". Testes positivamente correlacionados, comuns na prática (vários horizontes do mesmo sinal, ativos que andam juntos), ficam no meio do caminho.
- **Cresce com m:** com um corte fixo por teste, mais testes significam mais chances de errar, e a FWER aumenta (no caso independente, para quase 1). Para mantê-la em α, o corte de cada teste precisa cair conforme m cresce.
- **Controlar a FWER:** escolher o limite de cada teste de modo que a FWER fique abaixo de α. A forma mais simples é o [método de Bonferroni](#método-de-bonferroni-bonferroni-method): rejeitar só os p-valores menores que α/m, o que garante FWER ≤ α mesmo com testes dependentes.
- **O preço:** com m grande, o limite α/m fica minúsculo, e o teste perde [poder](#poder-de-um-teste-e-erros-tipo-i-e-ii-statistical-power-type-i-e-type-ii-error): para não errar nenhuma vez, deixa-se de ver efeitos que existem. Esse é o motivo de existirem critérios menos rígidos, como a [taxa de falsas descobertas](#taxa-de-falsas-descobertas-false-discovery-rate-fdr).
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seções 2 e 3), sem correção, a chance de algum falso positivo entre 136 regras correlacionadas é de 0,931 nos placebos, contra 0,9991 se fossem independentes: a dependência positiva fica no meio do caminho. Com o Bonferroni, a FWER medida cai para 0,021 nos p-valores por pregões, mas fica em 0,969 nos p-valores por minutos, que tratam como independentes minutos que compartilham retornos: a garantia vale só se cada p-valor estiver certo.

### Método de Bonferroni (*Bonferroni method*)
Para manter a [FWER](#taxa-de-erro-da-família-de-testes-family-wise-error-rate-fwer) em no máximo α ao testar m hipóteses, rejeita-se cada $H_{0j}$ só se o seu p-valor for **menor que α/m**. Com α = 0,05 e m = 100, o corte de cada teste vira 0,0005.
- **Por que funciona:** seja $A_j$ o evento de rejeitar $H_{0j}$ sendo ela verdadeira. A chance de pelo menos um desses erros é no máximo a soma das chances de cada um (a desigualdade da união): $\text{FWER} = P(\cup_j A_j) \le \sum_j P(A_j) \le m \cdot \frac{\alpha}{m} = \alpha$. A conta não supõe nada sobre a dependência entre os testes, então a garantia vale sempre.
- **P-valor ajustado:** a mesma regra, escrita do outro lado: multiplica-se cada p-valor por m (limitado a 1) e compara-se com α. No Python, `statsmodels.stats.multitest.multipletests(pvalores, alpha=0.05, method="bonferroni")`, que o laboratório do livro usa.
- **Exemplo do livro (gestores de fundos):** testando se o retorno médio de 5 gestores é zero, os p-valores são 0,006, 0,918, 0,012, 0,601 e 0,756. Sem correção, os gestores 1 e 3 passariam a 5%. Com Bonferroni, o corte é 0,05/5 = 0,01, e só o gestor 1 é rejeitado.
- **O defeito:** é **conservador**. A desigualdade da união pode ficar longe da igualdade, sobretudo com testes positivamente correlacionados, e a FWER real fica bem abaixo de α. O custo é [poder](#poder-de-um-teste-e-erros-tipo-i-e-ii-statistical-power-type-i-e-type-ii-error): com m grande, efeitos reais deixam de ser detectados. O [método de Holm](#método-de-holm-holms-method) controla a mesma FWER rejeitando sempre pelo menos as mesmas hipóteses.
- **Neste projeto:** ver as aplicações em [testes múltiplos e correção de Bonferroni](#testes-múltiplos-e-correção-de-bonferroni-multiple-testing-bonferroni-correction), na seção de regressão e inferência.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 3), das 18 regras com p < 5% por pregões, 2 passam pelo Bonferroni (corte de |t| de 4,2381 com 21 graus de liberdade), ambas a reversão de curto prazo do WDO.

### Método de Holm (*Holm's method*)
Uma versão do Bonferroni em degraus (*step-down*) que também mantém a [FWER](#taxa-de-erro-da-família-de-testes-family-wise-error-rate-fwer) em no máximo α, mas rejeita mais. Ordenam-se os p-valores do menor para o maior, $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$, e compara-se cada um com um corte que vai afrouxando:
1. o menor, $p_{(1)}$, com α/m (o mesmo corte do [Bonferroni](#método-de-bonferroni-bonferroni-method));
2. o segundo, $p_{(2)}$, com α/(m − 1);
3. o j-ésimo, $p_{(j)}$, com α/(m + 1 − j);
4. para-se no primeiro que **não** fica abaixo do seu corte (o livro o chama de L): ele e todos os maiores não são rejeitados; todos os anteriores são.

- **Por que rejeita pelo menos o mesmo que o Bonferroni:** o primeiro corte é igual ao do Bonferroni, e os seguintes só ficam maiores. Tudo o que o Bonferroni rejeita, o Holm também rejeita, e às vezes mais. Como os dois garantem FWER ≤ α (o Holm também sem supor nada sobre a dependência entre os testes), o Holm é sempre a melhor escolha.
- **O corte depende dos dados:** no Bonferroni, o limite α/m depende só de m. No Holm, o limite efetivo depende de quantos p-valores pequenos existem: no gráfico das aulas, a linha do Bonferroni é horizontal e a do Holm é uma curva que sobe, $\alpha/(m + 1 - j)$, e os pontos entre as duas são rejeitados só pelo Holm.
- **Exemplo do livro (gestores de fundos):** com os p-valores 0,006, 0,918, 0,012, 0,601 e 0,756 e α = 0,05, ordena-se: 0,006 < 0,05/5 = 0,01, rejeita; 0,012 < 0,05/4 = 0,0125, rejeita; 0,601 > 0,05/3, para. O Holm rejeita os gestores 1 e 3; o Bonferroni, só o 1.
- **Exemplo da lista (m = 10, α = 0,05):** com os p-valores 0,1; 0,3; 0,012; 0,001; 0,03; 0,0002; 0,05; 0,5; 0,99; 0,008, o Bonferroni (corte 0,005) rejeita só a 4ª (0,001) e a 6ª (0,0002); a 10ª (0,008) fica acima do corte. O Holm ordena: 0,0002 < 0,005, rejeita; 0,001 < 0,05/9 ≈ 0,0056, rejeita; 0,008 > 0,05/8 = 0,00625, para. Aqui os dois rejeitam as mesmas duas hipóteses: o Holm nunca rejeita menos, mas pode empatar.
- **No Python:** `multipletests(pvalores, alpha=0.05, method="holm")`, que devolve as decisões e os p-valores ajustados.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 3), o Holm rejeita as mesmas 2 regras que o Bonferroni, e a reversão de 1 minuto, com p de 0,0008 sozinha, tem p ajustado de 0,1083 entre as 136. Na simulação com a verdade conhecida (seção 5), o Holm acha 2,142 dos 14 efeitos, contra 2,134 do Bonferroni: com poucos efeitos entre muitas nulas, os degraus quase não andam.

### Método de Tukey (*Tukey's method*)
Controla a [FWER](#taxa-de-erro-da-família-de-testes-family-wise-error-rate-fwer) quando as hipóteses são **todas as comparações dois a dois** entre as médias de k grupos: $H_0: \mu_a = \mu_b$ para os $k(k-1)/2$ pares. Com os 5 gestores do livro, são 10 pares. O [Bonferroni](#método-de-bonferroni-bonferroni-method) usaria o corte α/10 em cada par; o Tukey usa a distribuição exata da **maior** diferença entre as médias dividida pelo erro-padrão, a **amplitude estudentizada** (*studentized range*). Ela leva em conta que os pares compartilham as mesmas médias e, por isso, são dependentes.
- **O que supõe:** grupos independentes, com observações normais e a mesma variância, como na ANOVA de um fator. É o caso dos gestores, cada um com os seus meses. O corte de |t| é o quantil de 1 − α da amplitude estudentizada dividido por √2.
- **O ganho:** pequeno, mas sempre a favor. O corte do Tukey nunca passa do do Bonferroni, e ele rejeita pelo menos o mesmo.
- **No Python:** `statsmodels.stats.multicomp.pairwise_tukeyhsd(valores, grupos)`, que o laboratório do livro usa.
- **Quando os grupos não são independentes:** se as mesmas unidades aparecem em todos os grupos (os mesmos pregões em todas as horas do dia), a comparação certa é [pareada](#comparação-pareada-paired-comparison-e-teste-de-mcnemar), pela diferença dentro de cada unidade. A versão do Tukey para esse caso é o [máximo de t reamostrado](#máximo-de-t-reamostrado-max-t-westfall-young-e-romano-wolf) das diferenças pareadas.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 4), entre as 10 horas do pregão, o Tukey corta |t| em 3,200, contra 3,309 do Bonferroni, e rejeita 19 dos 45 pares no WDO. A versão pareada por pregão, com erro-padrão 0,661 do de grupos independentes, rejeita 25 com o máximo de t.

### Método de Scheffé (*Scheffé's method*)
Controla a FWER para **qualquer contraste** entre as médias de k grupos, ou seja, qualquer combinação $\sum_i c_i \mu_i$ com $\sum_i c_i = 0$, inclusive os escolhidos **depois de olhar os dados**. No exemplo do livro, depois de ver as médias dos 5 gestores, testa-se se a média dos gestores 1 e 2 é igual à dos gestores 3, 4 e 5. Escolher o contraste depois de ver os dados é uma forma disfarçada de testar muitas hipóteses: a escolha recai sobre a combinação que parece mais diferente.
- **O corte:** vale para todos os contrastes possíveis de uma vez. Rejeita-se se $|t| > \sqrt{(k-1) F_{1-\alpha}(k-1, N-k)}$, em que F é a distribuição F com os graus de liberdade da ANOVA (N observações ao todo). Fica bem acima do corte de um teste só.
- **O preço:** como protege contrastes que ninguém vai testar, é conservador para os poucos que importam. Se o contraste foi escolhido **antes** de olhar os dados, basta o t de um teste.
- **Grupos pareados:** se as mesmas n unidades aparecem em todos os grupos, o maior t² entre todos os contrastes das diferenças dentro de cada unidade é o **T² de Hotelling** (*Hotelling's T²*), com $T^2 \frac{n-k+1}{(n-1)(k-1)} \sim F(k-1, n-k+1)$. Estimar a covariância das k − 1 diferenças com poucas unidades sai caro, e o corte sobe.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 4), o contraste (10h + 11h)/2 − (9h + 12h)/2 no log da volatilidade do WIN, a corcova da abertura de Nova York escolhida depois de ver as médias, tem p de 0,0093 sem correção e de 0,6470 pelo Scheffé (corte de |t| de 4,164). Pareado por pregão, são 0,0001 e 0,2196 pelo Hotelling (corte de 6,477, com 21 pregões). Nos 10 pregões de teste, que não participaram da escolha, o contraste tem t de 4,1451 (p de 0,0025): com dados novos, a hipótese escolhida depois vale como uma escolhida antes.

### Taxa de falsas descobertas (*false discovery rate*, FDR)
Com as contagens da [FWER](#taxa-de-erro-da-família-de-testes-family-wise-error-rate-fwer) (R rejeições, V delas falsas), a FDR é a **fração esperada de falsas descobertas entre as rejeições**: $\text{FDR} = E(V/R)$, com V/R = 0 quando não há rejeição. Controlar a FDR no nível q quer dizer que, **em média, no máximo** uma fração q das hipóteses rejeitadas são falsas descobertas.
- **Para que serve:** a FWER controla a chance de **pelo menos um** falso positivo, o que, com m grande, obriga a cortes tão rígidos que quase nada é rejeitado. Nos exemplos das aulas, quem testa 20.000 candidatos a remédio quer uma lista menor de promissores para investigar e aceita que alguns sejam alarmes falsos, desde que não sejam muitos. É a pergunta que a FDR responde.
- **Como ler, sem errar:** é uma garantia **em média** (sobre repetições do estudo), não para cada lista: numa lista em particular, a fração de falsas pode passar de q. É um limite **superior**, não inferior. E não é a chance de pelo menos uma falsa descoberta, que é a FWER.
- **Que q usar:** não há convenção como o 5%; valores como 10% ou 20% são comuns em triagens exploratórias, em que as descobertas ainda vão ser checadas.
- **Relação com a FWER:** se todas as nulas forem verdadeiras, qualquer rejeição é falsa, V/R = 1 sempre que R > 0, e a FDR é igual à FWER. Com um corte fixo de p-valor (como 0,05), ela cresce com m, como a FWER; havendo nulas falsas, a FDR depende de quantas são e do poder dos testes. A conta (m · 0,05)/m dá a fração esperada de testes rejeitados por engano entre **todos** os m, não a FDR, que divide pelas **rejeições**.
- **No mercado:** Barras, Scaillet e Wermers (2010) usam a FDR para estimar quantos fundos com alfa "significativo" tiveram só sorte.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 5), com a verdade conhecida (122 regras sem efeito e 14 com Sharpe diário de 0,5, em 1.000 placebos), o Benjamini-Hochberg com q = 0,1 tem FDR de 0,062 e FWER de 0,221: aceita algumas falsas descobertas para achar 0,322 dos efeitos, contra 0,153 do Holm.

### Método de Benjamini-Hochberg (*Benjamini-Hochberg procedure*)
O procedimento padrão para controlar a [FDR](#taxa-de-falsas-descobertas-false-discovery-rate-fdr) no nível q:
1. ordenam-se os p-valores, $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$;
2. compara-se cada $p_{(j)}$ com uma reta que cresce com a posição: $q \cdot j / m$;
3. acha-se o **maior** j em que $p_{(j)}$ fica abaixo da reta (o livro o chama de L);
4. rejeitam-se todas as hipóteses com p-valor até $p_{(L)}$, inclusive as que, no caminho, ficaram acima da reta.

- **A garantia:** com p-valores independentes (ou com certos tipos de dependência positiva), FDR ≤ q. Mais precisamente, a FDR fica em no máximo $q \cdot m_0/m$, em que $m_0$ é o número de nulas verdadeiras (com p-valores independentes e contínuos, é exatamente $q \cdot m_0/m$). Como $m_0 \le m$, o controle é um pouco mais rígido que q quando há efeitos.
- **Diferente do Holm:** o [Holm](#método-de-holm-holms-method) anda dos menores p-valores para os maiores e **para no primeiro** que falha (*step-down*). O Benjamini-Hochberg procura o **último** que passa (*step-up*), e o corte cresce na proporção de j, não como α/(m + 1 − j). O resultado são muito mais rejeições.
- **O exemplo das aulas:** com 2.000 hipóteses e nível 0,1, o Bonferroni (corte 0,1/2.000 = 0,00005) não rejeita nada; o Benjamini-Hochberg rejeita os pontos azuis: todos até o último que fica abaixo da reta laranja, inclusive os primeiros, que ficam acima dela. É o efeito do *step-up*.
- **No Python:** `multipletests(pvalores, alpha=q, method="fdr_bh")`, que o laboratório do livro usa; devolve as decisões e os p-valores ajustados, o menor q em que cada hipótese seria rejeitada.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 5), com q = 0,1 e p-valores por pregões, 6 das 136 regras são descobertas: a reversão de curto prazo do WDO (3 regras) e três de fluxo. Com os p-valores por minutos, seriam 21, e a chance de alguma descoberta nos placebos, que é a FDR quando todas as nulas são verdadeiras, vai a 0,987: o procedimento só garante a FDR se os p-valores estiverem certos.

### P-valor por reamostragem (*re-sampling p-value*)
Quando não se conhece a distribuição nula teórica da estatística de teste, ela pode ser construída a partir dos próprios dados. No t de duas amostras, $T = \frac{\hat\mu_X - \hat\mu_Y}{s\sqrt{1/n_X + 1/n_Y}}$, a teoria diz que T é aproximadamente N(0, 1) sob $H_0: E(X) = E(Y)$ **se $n_X$ e $n_Y$ forem grandes**. Com amostras pequenas ou dados muito assimétricos, essa aproximação falha, e a saída é o [teste de permutação](#teste-de-permutação-permutation-test):
1. calcula-se T nos dados originais;
2. para b = 1, …, B (por exemplo, 10.000): embaralham-se as $n_X + n_Y$ observações, as primeiras $n_X$ viram o grupo X e as restantes o grupo Y, e calcula-se $T^{*b}$;
3. o p-valor bilateral é a fração das estatísticas reamostradas pelo menos tão extremas quanto a original: $\frac{1}{B}\sum_b I(|T^{*b}| \ge |T|)$.
- **Quando vale a pena:** quando **não se conhece a distribuição da estatística sob H₀**: amostras pequenas, dados muito assimétricos ou uma estatística sem resultado teórico (uma diferença de medianas, uma razão de volatilidades). Se a distribuição nula é conhecida, usa-se direto, sem o custo computacional, e com amostras grandes os dois p-valores costumam coincidir. A distribuição sob a hipótese **alternativa** não entra no cálculo do p-valor, que só olha para H₀; ela importa para o [poder](#poder-de-um-teste-e-erros-tipo-i-e-ii-statistical-power-type-i-e-type-ii-error).
- **A lógica:** se H₀ for verdadeira (mais precisamente, se X e Y tiverem a mesma distribuição), os rótulos são intercambiáveis, e cada embaralhamento produz uma estatística tão plausível quanto a original. Os $T^{*b}$ formam a distribuição nula.
- **Exemplo da lista:** se 985 de 1.000 estatísticas $T^{*b}$ ficam entre −T e +T, as outras 15 são pelo menos tão extremas quanto T, e o p-valor bilateral é 15/1.000 = 1,5%.
- **Ruído e B:** o p-valor reamostrado é uma estimativa de Monte Carlo, com erro-padrão de cerca de $\sqrt{p(1-p)/B}$ (ver [número de reamostragens](#número-de-reamostragens-b-ruído-de-monte-carlo-e-semente-seed)). Com testes múltiplos, os cortes ficam minúsculos (0,05/100 = 0,0005 no Bonferroni), e B precisa ser grande o bastante para que p-valores desse tamanho possam aparecer: com B = 1.000, o menor p-valor possível é 0,001. É comum usar $(1 + \#\{|T^{*b}| \ge |T|\})/(B + 1)$, que nunca dá zero.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 6), a permutação de pregões (10.000 pareamentos dos sinais de um pregão com os retornos de outro) dá p-valores com correlação de 0,997 com os do t por pregões, nos log. Embaralhar minutos, como no livro, reproduz os p-valores errados do t por minutos (correlação de 0,961): a reamostragem herda a unidade escolhida.

### FDR por reamostragem (*re-sampling approach to the FDR*)
A reamostragem também permite estimar a [FDR](#taxa-de-falsas-descobertas-false-discovery-rate-fdr) sem calcular p-valores. Com m hipóteses, escolhe-se um corte c e rejeitam-se as que têm $|T_j| \ge c$: são **R** rejeições. Para estimar quantas delas seriam falsas (**V**), usa-se a distribuição nula reamostrada: em cada embaralhamento b, contam-se quantas das m estatísticas reamostradas passam do mesmo corte, e tira-se a média sobre os B embaralhamentos, $\hat V = \frac{1}{B}\sum_b \sum_j I(|T_j^{*b}| \ge c)$. A FDR estimada é $\hat V / R$, e o corte c se ajusta até ela chegar ao nível desejado.
- **A lógica:** nos embaralhamentos, todas as nulas são verdadeiras por construção; o número de estatísticas que passam do corte por acaso estima quantas rejeições falsas o corte produz nos dados reais.
- **Quando usar:** quando a distribuição nula teórica de cada $T_j$ é duvidosa e calcular m p-valores por permutação seria caro, como nos dados de expressão gênica do livro, com milhares de genes.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 6), o algoritmo 13.4 com permutações de pregões chega às mesmas 6 descobertas do Benjamini-Hochberg com q = 0,1, com 0,386 falsas esperadas.

### Máximo de t reamostrado (*max-T*; Westfall-Young e Romano-Wolf)
Uma forma de controlar a [FWER](#taxa-de-erro-da-família-de-testes-family-wise-error-rate-fwer) que usa a **correlação entre os testes**, em vez de ignorá-la como o [Bonferroni](#método-de-bonferroni-bonferroni-method). Com m estatísticas $T_1, \dots, T_m$, reamostra-se sob a nula com **o mesmo sorteio para todas** (por exemplo, a mesma permutação dos rótulos), o que preserva a dependência entre elas. Em cada reamostra b, guarda-se o maior $|T_j^{*b}|$. O quantil de 1 − α desses máximos é um corte c: rejeitam-se as hipóteses com $|T_j| > c$. Com todas as nulas verdadeiras, a chance de alguma passar de c é a chance de o máximo passar, e a FWER fica em α.
- **Por que rejeita mais que o Bonferroni:** com testes independentes, o corte fica perto do de Bonferroni. Com testes correlacionados, o máximo de m estatísticas parecidas é menor que o de m independentes, e o corte cai. No extremo de m cópias do mesmo teste, o corte é o de um teste só.
- **Em degraus (*step-down*):** como o [Holm](#método-de-holm-holms-method) em relação ao Bonferroni. A hipótese de maior |T| é comparada com o máximo entre todas; se for rejeitada, a seguinte é comparada com o máximo entre as que restam, e assim por diante, até a primeira que não passa. É o procedimento de Westfall e Young (1993); Romano e Wolf (2005) mostram condições mais gerais em que ele controla a FWER. O p-valor ajustado de cada hipótese é a fração das reamostras em que o máximo, entre ela e as que vêm depois, chega ao |T| observado.
- **A mesma família:** o [*reality check* de White (2000) e o teste SPA de Hansen (2005)](#reality-check-e-teste-spa-whites-reality-check-superior-predictive-ability-test), que perguntam se a melhor de muitas estratégias bate um referencial, usam o máximo reamostrado.
- **O cuidado:** a reamostragem precisa respeitar a dependência no tempo. Com séries, reamostram-se blocos (aqui, pregões inteiros); embaralhar observações encadeadas dá um máximo estreito demais.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 6), com 10.000 permutações de pregões, o quantil de 95% do maior |t| entre as 136 regras é de 3,854, contra 4,24 do Bonferroni. Em degraus, ele rejeita 3 regras, uma a mais que o Holm: a reversão de 1 minuto do WDO, com p ajustado de 0,0424 (0,1083 pelo Holm). Embaralhando minutos, o corte cai para 3,509, mas a nula de verdade, medida nos placebos, tem quantil de 95% de 12,512.

### Número efetivo de testes (*effective number of tests*)
Quantos testes **independentes** dariam o mesmo corte que um procedimento aplicado a m testes correlacionados. Se o corte que controla a FWER (por exemplo, o do [máximo de t reamostrado](#máximo-de-t-reamostrado-max-t-westfall-young-e-romano-wolf)) corresponde a um p-valor p* por teste, o número efetivo é α/p*: o m que o Bonferroni precisaria usar para chegar ao mesmo corte. Com testes correlacionados, fica abaixo de m.
- **Para que serve:** traduz a dependência entre os testes num número comparável a m, e mostra quanto um critério fixo, como o |t| > 3 de Harvey, Liu e Zhu (2016), protege numa família específica.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 9), as 136 regras valem 54,26 testes independentes: o mesmo sinal em 4 horizontes e sinais parecidos (ret e soma_ret_5) se movem juntos. Com 22 pregões, o |t| > 3 equivale a 7,33 testes, frouxo demais para esta família.

### Reality check e teste SPA (*White's reality check*, *superior predictive ability test*)
Perguntam se a **melhor** de k estratégias (ou modelos de previsão) bate um referencial, levando em conta que ela foi escolhida entre k. Seja $d_{k,t}$ o resultado da estratégia k no período t menos o do referencial. A hipótese nula é que nenhuma tem média positiva: $H_0: \max_k E(d_k) \le 0$. É uma nula **composta**: vale tanto se todas empatam com o referencial quanto se todas perdem.
- **O *reality check* de White (2000):** a estatística é $\max_k \sqrt{n}\,\bar d_k$. A distribuição nula vem de um bootstrap por blocos que sorteia os mesmos períodos para todas as estratégias, o que preserva a correlação entre elas. Cada estratégia é recentrada na própria média: em cada reamostra, entra $\sqrt{n}(\bar d_k^* - \bar d_k)$. O p-valor é a fração das reamostras em que o máximo recentrado passa do observado.
- **O SPA de Hansen (2005)** corrige dois problemas do *reality check*:
  - **padroniza:** usa o t de cada estratégia, $\sqrt{n}\,\bar d_k / \hat\omega_k$. Sem isso, o máximo é dominado pelas estratégias de maior variância, e uma boa estratégia de variância baixa passa despercebida;
  - **não recentra as estratégias claramente ruins:** recentrar todas em zero supõe o pior caso da nula, como se todas estivessem no limite. No SPA, uma estratégia com t abaixo de $-\sqrt{2\log\log n}$ fica com a própria média negativa e quase não entra no máximo. Assim, acrescentar estratégias ruins à lista não tira poder do teste.
- **As três versões do SPA:** a superior recentra todas (dá o maior p), a inferior só recentra as de média positiva (dá o menor p), e a consistente, entre as duas, é a recomendada.
- **Relação com o [máximo de t](#máximo-de-t-reamostrado-max-t-westfall-young-e-romano-wolf):** é a mesma ideia do máximo reamostrado, aplicada à nula unilateral e composta, em vez de "todas iguais a zero".
- **O cuidado com amostras curtas:** o bootstrap padroniza cada reamostra com o desvio-padrão da amostra original e deixa de fora a incerteza desse desvio-padrão. Com poucos períodos, a nula fica com caudas leves demais, e o p sai otimista.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 10), 272 estratégias (as 136 regras nos dois sentidos) contra não operar, com bootstrap de pregões. No bruto, a melhor bate não operar: o SPA dá p de 0,0018, e o *reality check*, sem padronizar, 0,4301. No líquido, nenhuma bate (SPA com p de 0,2663). Para o mesmo maior t do bruto, a permutação de pregões dá p de 0,0118: com 22 pregões, o SPA é otimista.

### Bayes empírico e fórmula de Tweedie (*empirical Bayes*, *Tweedie's formula*)
Quando se estimam muitos efeitos parecidos ao mesmo tempo (136 regras, milhares de genes), o conjunto das estimativas mostra como os efeitos verdadeiros se distribuem, e essa distribuição serve de *a priori* para cada um. É o **Bayes empírico**: a *priori* não vem de uma crença, mas dos próprios dados. A previsão de cada efeito é a média a posteriori, $E[\mu \mid z]$, que puxa a estimativa para o centro, mais quando a sorte explica mais.
- **A fórmula de Tweedie** (Robbins, 1956; Efron, 2011): se $z \mid \mu \sim N(\mu, \sigma_0^2)$, então $E[\mu \mid z] = z + \sigma_0^2 \frac{d}{dz}\log f(z)$, em que f é a densidade dos z observados. Basta estimar f com os próprios z (por exemplo, por núcleo), sem conhecer a distribuição dos μ.
- **A mistura de dois grupos:** uma versão paramétrica, com uma fração π0 sem efeito (μ = 0) e o resto com μ ~ N(0, τ²). Então $E[\mu \mid z] = P(\text{com efeito} \mid z)\cdot\frac{\tau^2}{\sigma_0^2+\tau^2}\,z$. A probabilidade de **não** ter efeito dado z é a FDR local de Efron, a versão ponto a ponto da [FDR](#taxa-de-falsas-descobertas-false-discovery-rate-fdr).
- **Por que corrige a [maldição do vencedor](#viés-do-erro-de-validação-cruzada-na-escolha-de-modelos-optimism-maldição-do-vencedor-winners-curse):** a estimativa escolhida por ser a maior tende a ter erro positivo. A média a posteriori depende só de z, e não de como z foi escolhido, então desconta esse erro também no vencedor.
- **Parentesco:** encolher muitas médias para zero com um fator estimado dos dados é o estimador de James-Stein, e é o mesmo espírito do [ridge](#ridge-ridge-regression).
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 12), a mistura estima que 0,600 das 136 regras não têm efeito. Só com o treino, ela leva as 6 descobertas do Benjamini-Hochberg a 0,676 do resultado do treino (mediana), e o teste entregou 0,556. No zoológico inteiro, encolher reduz o erro do treino sem encolher, mas empata com prever zero; com 6 descobertas e 10 pregões de teste, o ruído do alvo é grande demais para ordenar os métodos pelo erro quadrático.

---

## Validação de modelos

### Retorno futuro (alvo; *forward return*) e viés de *look-ahead* (*look-ahead bias*)
O alvo de um modelo de previsão é o que acontece **depois** (ex.: `fwd_ret_1`, o retorno do próximo minuto). *Look-ahead* é usar, sem querer, informação que ainda não estaria disponível no momento da decisão. Isso produz resultados ótimos e falsos.
- **Aqui:** `front_month()` escolhe o vencimento pelo volume do dia inteiro, o que às 9h não seria conhecido. É aceitável para estudar barras, porque a troca é nítida, mas não para simular uma estratégia. O mesmo cuidado vale para a padronização e para o limiar "agitado" do cap. 2, que são calculados só com o treino.

### Mudança de regime (*regime change*; não estacionariedade, *non-stationarity*)
O comportamento do mercado muda ao longo do tempo (volatilidade, volume, correlações). Um modelo treinado num período pode encontrar outro "mundo" no teste.
- **Aqui:** o treino dos caps. 2 a 4 inclui 26/10. Com 22 pregões, o teste (11/11 a 19/11) foi mais calmo: só 39–41% dos minutos ficaram acima da mediana de |retorno| do treino. Com 27, o teste (17/11 a 27/11) foi mais agitado: 55% (WDO) e 52% (WIN). Com 32, o teste (23/11 a 04/12) teve agitação parecida com a do treino (50% e 52%), mas quase o dobro de minutos extremos no WDO (9,4%, contra 5% no treino).

### QLIKE e funções de perda robustas (*robust loss functions*)
Em previsão de volatilidade, o alvo observado (um retorno ao quadrado, uma volatilidade realizada) é só uma medida ruidosa da volatilidade verdadeira. Patton (2011) mostra que, nessa situação, só algumas funções de perda ordenam as previsões corretamente: o erro quadrático na escala da **variância** e a **QLIKE**, $L = \log f + \hat\sigma^2/f$, com f a previsão da variância e $\hat\sigma^2$ a variância realizada. O erro quadrático na escala da volatilidade, que é o do R² deste estudo, não tem essa garantia. A QLIKE mede o erro relativo, então um período calmo pesa tanto quanto um agitado, e pune mais prever volatilidade baixa demais do que alta demais.
- **Aqui:** no [cap. 6](notebooks/ch06_model_selection.ipynb) (seção 11), o HAR da amplitude ganha do HAR em QLIKE em todos os horizontes; com 30 minutos no WIN, os modelos com 45 features ganham do HAR em R² e perdem em QLIKE, mas nenhuma das duas diferenças passa de 2 erros-padrão.
- **No [cap. 8](notebooks/ch08_tree_based.ipynb)** (seção 12): nos horizontes, a perda de 16,5 pontos de R² do boosting no WIN em 30 minutos vira uma diferença de QLIKE de 0,7 erro-padrão. No 1 minuto, o R² premia prever a média do \|retorno\|, e a QLIKE, a raiz da média do seu quadrado, bem maior com caudas gordas (4,48 contra 3,14 bps no WDO): cada régua favorece um modelo diferente, e o veredito chega a se inverter.
- **No [cap. 10](notebooks/ch10_deep_learning.ipynb)** (seção 10): no WIN em 30 minutos, o horário soma de 6,49 a 7,88 pontos de R² ao HAR e quase não muda a QLIKE, enquanto a LSTM melhora as duas (QLIKE 0,044 abaixo da do HAR, erro-padrão de 0,010, em todos os 10 pregões). O desvio-padrão de log(realizada ÷ prevista), usado no [dimensionamento pela volatilidade](#dimensionamento-pela-volatilidade-volatility-targeting), também olha para a razão entre o realizado e o previsto, mas, ao contrário da QLIKE, não penaliza o nível da previsão.

### Validação *walk-forward*
Treinar com o passado e testar no período seguinte, avançando a janela no tempo. É a forma correta de validar em séries temporais. O k-fold aleatório mistura passado e futuro e vaza informação (cap. 5 do ISLP). Com **janela expansiva**, o treino acumula todo o passado; com **janela móvel**, só os últimos períodos.
- **Aqui:** no [cap. 4](notebooks/ch04_classification.ipynb) (seção 13.2), janela expansiva por pregão: treina até o dia d − 1 e testa no dia d, de 03/11 a 04/12 (23 dias). A logística do WIN ganha do melhor chute de cada dia em 20 dos 23. No [cap. 5](notebooks/ch05_resampling.ipynb) (seção 3), o walk-forward escolheu um K do KNN pior no teste que os blocos de pregões: nunca usar o futuro não garante que o período validado se pareça com o de uso.

### Comparação pareada (*paired comparison*) e teste de McNemar
Para comparar dois modelos no mesmo conjunto de teste, olha-se a diferença de erro **caso a caso**. Os casos em que os dois acertam ou os dois erram não dizem quem é melhor; só contam os casos em que um acerta e o outro erra. O **teste de McNemar** formaliza isso para observações independentes. Com modelos parecidos, o erro-padrão pareado é muito menor que o de comparar duas taxas soltas.
- **Aqui:** na seção 13.1 do cap. 4, o erro-padrão da diferença entre logística e LDA cai de 0,92 ponto (sem parear) para 0,19 (WDO) e 0,17 (WIN) (pareado). No [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 4), comparar a volatilidade de duas horas dentro de cada pregão dá um erro-padrão de 0,661 (WDO) e 0,71 (WIN) do de grupos independentes, porque tira o nível do dia.

### Bootstrap por blocos (*block bootstrap*)
Com dados dependentes no tempo, sortear observações soltas no [bootstrap](#bootstrap) quebra a dependência e subestima a incerteza. O bootstrap **por blocos** sorteia blocos de observações consecutivas: **blocos móveis** de L períodos (Künsch, 1989) ou blocos naturais, como pregões inteiros. O bloco precisa ser longo o bastante para conter a dependência. O número efetivo de observações independentes fica menor que o número de linhas.
- **Aqui:** no cap. 4, o erro-padrão do ganho da logística sobre o chute constante é 3,2 (WDO) e 2,7 pontos (WIN) sorteando pregões, contra 0,9 pela fórmula que supõe minutos independentes. No [cap. 5](notebooks/ch05_resampling.ipynb) (seção 7.2), em estatísticas de volatilidade o erro-padrão cresce com o bloco até o pregão inteiro: por pregões, 2,6 vezes o HAC na inclinação do cap. 3 e 8 vezes o bootstrap comum no \|retorno\| médio do WIN.

### Regra de negociação e resultado (*trading rule*, *profit and loss*, P&L)
Uma **regra de negociação** transforma a informação disponível em posição: aqui, comprar quando uma feature é positiva e vender quando é negativa, mantendo cada posição por h minutos. O **resultado** (P&L, de *profit and loss*) é o que a posição rende: a soma, minuto a minuto, da posição vezes o retorno seguinte, em bps por pregão para uma unidade de posição.
- **A carteira em parcelas:** com horizonte h, cada sinal abre 1/h de unidade por h minutos, e a posição é a média dos últimos h sinais. A mesma conta se escreve como a soma, em cada minuto, do sinal vezes a média dos h retornos seguintes. É o formato das carteiras sobrepostas de Jegadeesh e Titman (1993), no estudo do momento em ações.
- **Bruto e líquido:** o resultado bruto ignora custos; o líquido desconta o [custo de transação](#custo-de-transação-e-giro-transaction-cost-turnover).
- **O resultado do pregão como observação:** testar se o resultado médio é zero com o t dos resultados diários é o teste dos gestores de fundos do cap. 13 do livro, com o pregão no lugar do mês. Os minutos de um pregão não são independentes (com h > 1, compartilham retornos), e o resultado do pregão os soma.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb), 136 regras (17 sinais × 4 horizontes × 2 ativos). Seguir o retorno do último minuto no WDO perde 65,74 bps por pregão no treino: a regra contrária, a reversão, ganharia antes do custo.

### Custo de transação e giro (*transaction cost*, *turnover*)
Cada negócio a mercado paga o **spread**: quem compra paga o ask, e quem vende recebe o bid. Em relação ao preço do meio, cada unidade negociada custa meio spread. O **giro** é a soma das mudanças de posição, em módulo (abrir, inverter e zerar contam), e o custo de um período é o giro vezes o custo por unidade. Além do spread, há as taxas da bolsa e da corretora e o impacto de ordens grandes no preço: o meio spread é um piso.
- **O conflito com o sinal:** os sinais mais fortes de curtíssimo prazo trocam de lado o tempo todo. Uma regra pode ter resultado bruto significativo e líquido negativo, porque o que ela captura é do tamanho do spread que paga.
- **Custo de equilíbrio (*break-even cost*):** o custo por unidade que zera o resultado líquido, ou seja, o resultado bruto dividido pelo giro. Diz quanto a execução precisaria custar para a regra se pagar.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 8), com meio tick por unidade (0,457 bps no WDO e 0,141 no WIN), a reversão de 1 minuto do WDO negocia 581,45 unidades por pregão: 265,82 bps de custo contra 65,74 de resultado bruto. Das 6 regras descobertas pelo Benjamini-Hochberg, só imbalance_l2 do WIN com h = 15, com giro de 38,06, continua positiva (12,19 bps por pregão no treino e 1,91 no teste). Na seção 10, as descobertas do WDO só se pagariam com um custo de 0,247 a 0,428 do meio tick por unidade.

### Índice de Sharpe (*Sharpe ratio*)
O resultado médio dividido pelo seu desvio-padrão, no mesmo período: $\text{SR} = \bar r / s_r$. Numa carteira, usa-se o retorno acima da taxa livre de risco; num contrato futuro, que não empata o valor do contrato, o próprio resultado. Mede o retorno por unidade de risco e não depende do tamanho da posição.
- **Relação com o t:** com n períodos independentes, o t da média é $\text{SR}\sqrt{n}$. O Sharpe diário é, assim, o tamanho do efeito no teste dos resultados diários, e o [poder](#poder-de-um-teste-e-erros-tipo-i-e-ii-statistical-power-type-i-e-type-ii-error) depende dele e de n: o t segue uma t não central com parâmetro $\text{SR}\sqrt{n}$.
- **Escala:** com dias independentes, o Sharpe anual é o diário vezes $\sqrt{252}$ (os dias úteis do ano).
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seções 1 e 9), com 22 pregões, 80% de poder a 5% exige um Sharpe diário de 0,63 com um teste só e de 1,02 com o corte do máximo de t entre as 136 regras.
- **Seleção:** o maior Sharpe entre muitas estratégias é inflado pela sorte; ver o [Sharpe deflacionado](#sharpe-deflacionado-deflated-sharpe-ratio).

### Sharpe deflacionado (*deflated Sharpe ratio*)
O Sharpe da melhor estratégia entre N tentativas, descontado do que a sorte daria (Bailey e López de Prado, 2014). Tem duas partes:
- **O maior Sharpe esperado por sorte:** com N tentativas independentes, todas sem efeito, e V a variância do Sharpe estimado entre elas, o máximo tem média de cerca de $\text{SR}_0 = \sqrt{V}\left[(1-\gamma)\,\Phi^{-1}(1 - 1/N) + \gamma\,\Phi^{-1}(1 - 1/(N e))\right]$, em que γ ≈ 0,5772 é a constante de Euler-Mascheroni.
- **A probabilidade:** o Sharpe deflacionado é $\Phi\left(\frac{(\widehat{\text{SR}} - \text{SR}_0)\sqrt{n-1}}{\sqrt{1 - \gamma_3\,\widehat{\text{SR}} + \frac{\gamma_4 - 1}{4}\widehat{\text{SR}}^2}}\right)$, com n períodos, $\gamma_3$ a assimetria e $\gamma_4$ a curtose dos resultados. O denominador é o erro-padrão do Sharpe estimado com resultados não normais (Mertens, 2002): assimetria negativa e caudas pesadas o aumentam. Com SR0 = 0, sem desconto pela seleção, é o Sharpe probabilístico (*probabilistic Sharpe ratio*). Lido como 1 − p, testa se o Sharpe verdadeiro passa de SR0.
- **Os cuidados:**
  - N é o número de tentativas **independentes**, menor que o de estratégias testadas quando elas são correlacionadas (ver [número efetivo de testes](#número-efetivo-de-testes-effective-number-of-tests));
  - V deveria medir só a sorte. A receita do artigo usa a variância dos Sharpe entre as tentativas, que também inclui os efeitos reais e, depois do custo, as diferenças de custo;
  - a fórmula mede a distância até o máximo **esperado** com o erro-padrão de um Sharpe só, mais largo que a variação do máximo de muitos, e por isso é conservadora.
- **Aqui:** no [cap. 13](notebooks/ch13_multiple_testing.ipynb) (seção 12), com 108,52 tentativas e a variância do Sharpe sem efeito medida nos placebos, o SR0 é de 0,5709, perto da média do máximo nas permutações de pregões (0,5977). A melhor estratégia bruta, de Sharpe diário 0,9564, tem Sharpe deflacionado de 0,8983; a melhor líquida, de 0,3655. Com a variância entre as 272 estratégias, o SR0 do líquido vai a 2,7351.

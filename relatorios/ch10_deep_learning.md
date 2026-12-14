# Cap. 10: Aprendizado profundo aplicado a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Todas as escolhas usam o treino (20/10 a 19/11, 22 pregões); o teste (23/11 a 04/12, 10 pregões) só confere. **Versão:** 14/12/2026. **Detalhamento e código:** [notebook do cap. 10](../notebooks/ch10_deep_learning.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#aprendizado-profundo-islp-cap-10).

---

## Perguntas respondidas

**1. Uma rede neural com as 48 features prevê a intensidade do minuto seguinte melhor que os modelos mais simples?**
Não. A rede de camada única do lab do livro tem R² no teste de 19,35% (WDO) e 16,64% (WIN), contra 19,36% e 16,39% do HAR da amplitude, que tem 4 parâmetros; as diferenças ficam abaixo dos erros-padrão. Como no exemplo do livro com os salários do beisebol, o modelo simples faz o mesmo ([A1](#a1-rede-de-camada-única-notebook-seção-1)).

**2. E na classificação do minuto agitado?**
A rede de várias camadas do exemplo dos dígitos manuscritos não melhora a ordenação (AUC no nível da dos outros modelos). Ela melhora as probabilidades no WIN e as piora no WDO ([A2](#a2-rede-de-várias-camadas-notebook-seção-2)).

**3. O que regulariza uma rede nestes dados, e como validar?**
A parada antecipada basta: com a época escolhida nos 5 últimos pregões do treino, a rede sem regularização, com ridge ou com dropout vai igual no teste. Sem parar, a rede sem regularização cai, no WIN, de 16,23% de R² no teste na época escolhida para 12,53% na 60ª. A validação do lab, com minutos ou janelas sorteadas, estima R² de 24,64% a 30,91%, contra 15,41% a 19,59% no teste, mas escolhe épocas parecidas ([A3](#a3-ajuste-e-regularização-notebook-seção-3) e [A5](#a5-rede-recorrente-notebook-seção-5)).

**4. Com a mesma janela de minutos, a RNN prevê melhor que a autorregressão?**
Ela ganha da autorregressão por mínimos quadrados quando a janela é longa, porque esta se ajusta ao ruído das defasagens distantes (com 60 minutos, 15,18% contra 7,78% no WIN). Contra a autorregressão com ridge, empata, como no exemplo da NYSE do livro: +0,44 ponto no WDO e −0,04 no WIN, com erros-padrão de 0,48 e 0,49 ([A4](#a4-a-autorregressão-notebook-seção-4), [A5](#a5-rede-recorrente-notebook-seção-5) e [A7](#a7-comparação-no-teste-notebook-seção-7)).

**5. A LSTM, o modelo mais profundo, prevê melhor que a RNN?**
Não nestes dados. Ela usa mais memória que a RNN, mas a diferença no teste muda de sinal de um ativo para o outro: −0,19 ponto no WDO e +0,52 no WIN, com erros-padrão de 0,16 e 0,35. A escolha da LSTM, e como ela funciona, estão na seção [O modelo mais profundo](#o-modelo-mais-profundo-por-que-a-lstm-e-como-ela-funciona) ([A6](#a6-lstm-notebook-seção-6) e [A7](#a7-comparação-no-teste-notebook-seção-7)). Nos horizontes de 15 e 30 minutos, também não há vencedor claro entre as duas ([A10](#a10-volatilidade-dos-próximos-15-e-30-minutos-notebook-seção-10)).

**6. No minuto seguinte, algum modelo de sequência passa o HAR da amplitude?**
Não. A RNN fica 0,44 e 1,21 ponto abaixo dele, e a LSTM, 0,63 e 0,68; no WIN, as diferenças chegam a 2 erros-padrão ou mais. No minuto seguinte, o que melhora a previsão segue sendo a forma de resumir a memória, e não a flexibilidade do modelo ([A7](#a7-comparação-no-teste-notebook-seção-7)). Na volatilidade dos próximos 30 minutos do WIN, o quadro muda (pergunta 9).

**7. O que cada modelo lembra do passado?**
A RNN, quase só os últimos 10 minutos (de 93,2% a 98,7% do peso); a LSTM, mais (68,7% e 91,3% nos últimos 10); a autorregressão com ridge espalha o peso pela hora inteira; o HAR combina os últimos minutos com uma média de 30 ([A8](#a8-a-memória-de-cada-modelo-notebook-seção-8)).

**8. A dupla descida aparece nestes dados?**
O formato aparece: o erro de teste dispara quando a spline interpola os 20 pontos e volta a cair depois. Mas a interpolação de norma mínima fica muito pior que a reta, e até que prever a média: com pouco sinal, interpolar é sobreajuste ([A9](#a9-dupla-descida-notebook-seção-9)).

**9. Em horizontes mais longos, as redes passam o HAR?**
No WIN, em 30 minutos, sim. Na volatilidade dos próximos 30 minutos, a LSTM tem R² no teste de 52,28%, contra 47,21% do HAR com o mesmo horário das redes: +5,07 pontos, com erro-padrão de 1,43 e erro menor em 9 de 10 pregões. A QLIKE e a validação vão na mesma direção; em 15 minutos, a vantagem some. O ganho vem de ponderar os minutos da janela com pesos flexíveis, e não da memória longa nem de um resumo que se some ao HAR: nenhuma das extensões testadas dele passa de 47,76%. Também não há evidência de que venha da não linearidade: a autorregressão linear com as mesmas entradas das redes chega ao R² delas na validação, mas cai para 41,71% no teste, em que as redes perdem só o que o HAR perde. No WDO, não: as redes ficam abaixo do HAR, que já tem R² de 58,37% e 61,77% ([A10](#a10-volatilidade-dos-próximos-15-e-30-minutos-notebook-seção-10)).

**10. Para que serve essa previsão, se a direção não é previsível?**
Para dimensionar a posição. Com o tamanho inversamente proporcional à volatilidade prevista pelo HAR, o risco realizado varia bem menos que com tamanho fixo (desvio-padrão de log ρ de 27,50% a 33,78%, contra 42,98% a 47,66%) e fica perto do nível planejado mesmo quando o mercado muda: no WDO, 4,85% acima, contra 28,66% com tamanho fixo. O risco passa do dobro do planejado em no máximo 3,90% dos minutos, contra até 18,15%. As redes melhoram o dimensionamento no WIN e o pioram no WDO ([A11](#a11-dimensionamento-pela-volatilidade-notebook-seção-103)).

**11. Por que, no minuto seguinte, os modelos ficam tão parecidos?**
Com as escolhas da validação, o HAR, o lasso, a rede de camada única, a autorregressão com ridge, a RNN e a LSTM ficam entre 18,48% e 19,46% de R² no teste do WDO e entre 15,18% e 16,64% no WIN, com de 4 a 2.501 parâmetros. Há três motivos, cada um com apoio nos dados:
- **O alvo é muito ruidoso.** O \|retorno\| de um minuto é um único sorteio em torno da volatilidade daquele minuto: mesmo quem a conhecesse erraria muito. É o [erro irredutível](../GLOSSARIO.md#fx-erro-redutível-e-erro-irredutível-reducible-e-irreducible-error) do cap. 2, e ele põe um teto baixo no R² de qualquer modelo. Na volatilidade dos próximos 30 minutos, a média de 30 retornos, com menos ruído, o mesmo HAR vai de 19,36% para 61,77% (WDO) e de 16,39% para 39,33% (WIN), e as diferenças entre modelos aparecem: no WIN, de 39,33% (HAR) a 52,28% (LSTM) ([A10](#a10-volatilidade-dos-próximos-15-e-30-minutos-notebook-seção-10)).
- **O que há de previsível é simples:** sobretudo o nível recente da volatilidade, que o HAR resume com três médias. Com as 48 features, a rede e o lasso empatam com ele ([A1](#a1-rede-de-camada-única-notebook-seção-1)); os modelos põem quase todo o peso nos minutos recentes ([A8](#a8-a-memória-de-cada-modelo-notebook-seção-8)); a autorregressão não linear não ganha da linear ([A5](#a5-rede-recorrente-notebook-seção-5)); e, com pouco sinal, mais flexibilidade vira sobreajuste ([A9](#a9-dupla-descida-notebook-seção-9)).
- **O teste é curto.** Com 10 pregões, os erros-padrão das diferenças de R² no minuto seguinte ficam entre 0,16 e 0,66 ponto, e diferenças menores que isso não se distinguem do acaso ([A7](#a7-comparação-no-teste-notebook-seção-7)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 a 9.** O alvo principal é o \|retorno\| do minuto seguinte (bps); a rede de várias camadas classifica o minuto seguinte agitado (\|retorno\| acima da mediana do treino). As redes densas usam as 48 features dos caps. 8 e 9.
2. **Validação nos 5 últimos pregões do treino** (a versão recomendada; ajuste nos 17 primeiros). É um bloco só, e não 5 blocos como nos capítulos anteriores, porque cada rede leva de segundos a minutos para ajustar. A versão do lab do livro, com 20% dos minutos (ou das janelas) sorteados, aparece ao lado nas seções 3 e 5. Escolhida a época, a rede é ajustada de novo no treino inteiro por esse número de épocas.
3. **Redes em PyTorch, na CPU** (`src/redes.py`): otimizador Adam, minilotes de 512 minutos, taxa de aprendizado de 0,001 nas redes densas (até 60 épocas) e de 0,003 nas recorrentes (até 40 épocas, para caber no tempo). Entradas padronizadas com o pedaço de ajuste; na regressão, o alvo também, com as previsões convertidas de volta para bps.
4. **5 sementes por rede, com a média das previsões.** O objetivo de uma rede não é convexo, e cada semente (pesos iniciais, sorteio dos lotes e do dropout) leva a uma rede diferente. A época é escolhida pelo R² (ou log-loss) de validação da média das 5.
5. **As arquiteturas são as dos labs do livro, sem escolha por validação:** camada única com 50 unidades ReLU e dropout de 0,4 (Hitters); 256 e 128 unidades com dropout de 0,4 e 0,3 (MNIST), com uma saída sigmoide no lugar das 10 da softmax; RNN com 12 unidades e dropout de 0,1 no estado final (NYSE); autorregressão não linear com 32 unidades e dropout de 0,5 (NYSE). A LSTM usa as mesmas 12 unidades e o mesmo dropout da RNN.
6. **Janelas:** em cada minuto, 4 séries (\|retorno\|, retorno com sinal, amplitude e log do volume) e uma coluna que marca se a posição existe; L = 5 (o do livro), 30 e 60 minutos. A janela não atravessa a noite nem as pausas; antes da abertura, as séries valem 0 (a média, depois de padronizadas). O horário do minuto t (o minuto do pregão e as 6 faixas do cap. 6) entra na camada de saída das redes recorrentes e como colunas na autorregressão.
7. **Autorregressão** por mínimos quadrados e com ridge (λ de 1 a 100.000, nas colunas padronizadas), com λ escolhido na mesma validação. O HAR da amplitude, a referência dos caps. 6 a 9, é ajustado por mínimos quadrados.
8. **Memória** medida com janelas de 60 minutos: nas redes, a média do valor absoluto da derivada da previsão em relação a cada entrada padronizada, nas janelas completas do teste; na autorregressão com ridge, o valor absoluto dos coeficientes padronizados; no HAR, o peso implícito de cada minuto da amplitude.
9. **Dupla descida** com splines naturais (`ISLP.transforms.NaturalSpline`) em 20 pontos sorteados, 100 sorteios; acima de 20 graus de liberdade, a solução de norma mínima (pseudoinversa). Mediana entre os sorteios, porque a extrapolação de poucos sorteios domina a média.
10. **R² e erros-padrão:** todo R² é o [R² fora da amostra](../GLOSSARIO.md#r-fora-da-amostra-out-of-sample-r-mse-relativo): 1 − erro quadrático do modelo ÷ erro quadrático de prever sempre a média do pedaço de ajuste; negativo quer dizer que o modelo erra mais que essa média. As diferenças de R² e de log-loss no teste vêm com bootstrap por pregões do teste (cap. 5), com 2.000 reamostragens. Há um único período de teste, de 10 pregões: diferenças de 1 a 2 erros-padrão são indícios, e não provas.
11. **Horizontes (seção 10):** o alvo é a volatilidade realizada dos próximos 15 e 30 minutos (`vol_fwd_h`, a raiz da média dos retornos de 1 minuto ao quadrado, em bps, sem atravessar a noite), como nos caps. 6 a 8. A RNN e a LSTM têm janela de 60 minutos e o mesmo protocolo das seções 5 e 6, ajustadas no alvo de cada horizonte. As referências são o HAR da amplitude, o HAR com o horário em faixas (o mesmo das redes), o HAR com o horário curvo do cap. 7 e só o horário curvo; na seção 10.1, também extensões do HAR e a autorregressão linear com as mesmas entradas das redes (a janela de 60 minutos achatada e o horário em faixas), por mínimos quadrados e com ridge. Os alvos de minutos vizinhos se sobrepõem; o bootstrap por pregões leva isso em conta.
12. **Dimensionamento (seção 10.3):** a posição aberta no minuto t tem tamanho inversamente proporcional à volatilidade prevista para os h minutos seguintes, e o risco realizado dela é proporcional a ρ = volatilidade realizada ÷ prevista. O nível planejado é a média de log ρ no treino, com as previsões do próprio modelo; no teste, mede-se a variação do risco (o desvio-padrão de log ρ), o nível em relação ao planejado e a frequência de risco acima do dobro do planejado. Não há custos de transação nem limites de posição: a medida é só do risco.

---

## O modelo mais profundo: por que a LSTM e como ela funciona

**As opções do livro.** Além da RNN simples, o livro cita a LSTM, que ele ajusta nas críticas de filmes (IMDB) e que ali fica bem acima da RNN simples; RNNs com mais camadas recorrentes empilhadas; RNNs bidirecionais, que leem a sequência nos dois sentidos; modelos Seq2Seq, de sequência para sequência, usados em tradução; e a convolução numa dimensão, que trata a sequência como uma imagem de uma linha.

**Por que a LSTM.**
- **É a que o livro ajusta e compara com a RNN simples**, então a mesma comparação pode ser refeita aqui.
- **Ataca a limitação conhecida da RNN simples.** Na RNN, o efeito de um minuto antigo sobre a previsão passa por uma multiplicação pela matriz de pesos U a cada passo e tende a sumir: é o **gradiente que some**. Com janelas de 30 e 60 minutos, e com uma referência (o HAR) que usa médias de 30 minutos, a memória longa é exatamente o que está em jogo.
- **As outras não atacam essa limitação ou não se aplicam.** Empilhar camadas aumenta a profundidade, mas cada camada tem o mesmo problema de memória. A leitura bidirecional e o Seq2Seq servem a textos e traduções, em que o contexto vem dos dois lados ou a saída é uma sequência; aqui, a saída é um número só, no fim da janela. A convolução numa dimensão aplica o mesmo filtro curto ao longo da janela e reconhece padrões do tamanho do filtro; só empilhando camadas ela alcança minutos mais distantes. Ela troca a memória da RNN por filtros, em vez de corrigir a perda de memória.
- **Cabe nos dados:** com 12 unidades, a LSTM tem 932 parâmetros (a RNN tem 248, e a autorregressão com L = 60, 308), poucos para os 12 mil minutos do treino. Os transformers, baseados em atenção (cada posição da sequência combina diretamente todas as outras, com pesos calculados a partir dos próprios dados), não são ajustados no livro e costumam precisar de muito mais dados.

**Como ela funciona.** A LSTM (*long short-term memory*) lê a janela minuto a minuto, como a RNN, mas carrega duas trilhas: o estado $h_\ell$, de curto prazo, e uma **célula** $c_\ell$, de longo prazo. A cada minuto, três **portões**, números entre 0 e 1 calculados a partir do minuto atual $X_\ell$ e do estado anterior, decidem o que acontece com a célula:

$$
\begin{aligned}
f_\ell &= \sigma(W_f X_\ell + U_f h_{\ell-1} + b_f) &&\text{(esquecer: quanto da célula anterior fica)}\\
i_\ell &= \sigma(W_i X_\ell + U_i h_{\ell-1} + b_i) &&\text{(entrada: quanto da informação nova entra)}\\
\tilde c_\ell &= \tanh(W_c X_\ell + U_c h_{\ell-1} + b_c) &&\text{(a informação nova)}\\
o_\ell &= \sigma(W_o X_\ell + U_o h_{\ell-1} + b_o) &&\text{(saída: quanto da célula aparece no estado)}\\
c_\ell &= f_\ell \odot c_{\ell-1} + i_\ell \odot \tilde c_\ell, \qquad h_\ell = o_\ell \odot \tanh(c_\ell)
\end{aligned}
$$

(σ é a sigmoide e ⊙, o produto elemento a elemento). A célula é atualizada por **soma**, e não por uma nova multiplicação por U como na RNN. Quando o portão de esquecer fica perto de 1, a informação de um minuto antigo atravessa a janela quase intacta, e o gradiente também. Para quem conhece volatilidade: com $f_\ell = \lambda$ e $i_\ell = 1 - \lambda$ fixos, a célula é exatamente uma **média móvel exponencial** (EWMA) de $\tilde c$. Na LSTM, o fator de decaimento é aprendido e muda a cada minuto conforme o que entra; a rede pode, por exemplo, reter um choque grande por mais tempo e esquecer depressa um minuto calmo. A saída usa o estado no fim da janela, como na RNN. São 4 conjuntos de pesos no lugar de 1, por isso cerca de 4 vezes os parâmetros da RNN com as mesmas unidades.

**O que se viu aqui.** A LSTM de fato lembra mais: concentra menos peso nos últimos 10 minutos que a RNN, e o resultado dela muda de 30 para 60 minutos de janela, enquanto o da RNN fica idêntico. Mas a memória extra não vira previsão melhor: contra a RNN, a LSTM perde por pouco no WDO e ganha por pouco no WIN, sem significância, e nenhuma das duas passa o HAR da amplitude ([A6](#a6-lstm-notebook-seção-6) a [A8](#a8-a-memória-de-cada-modelo-notebook-seção-8)). Na volatilidade dos próximos 30 minutos, a LSTM olha ainda mais para trás, e as duas redes passam o HAR no WIN; mas a RNN, que quase não usa os minutos de mais de 30 atrás, também passa, e entre as duas, de novo, não há vencedor claro ([A10](#a10-volatilidade-dos-próximos-15-e-30-minutos-notebook-seção-10)).

---

## Achados

### A1. Rede de camada única (notebook, seção 1)
- **A rede empata com os modelos lineares:** 19,35% de R² no teste do WDO, contra 19,36% do HAR da amplitude e 19,46% do lasso; 16,64% no WIN, contra 16,39% e 15,82%. As diferenças para o HAR (−0,01 e +0,25 ponto) ficam abaixo dos erros-padrão (0,44 e 0,43). O erro absoluto médio, a medida do livro, fica entre 2,03 e 2,05 bps no WDO e entre 2,42 e 2,44 no WIN, em todos os modelos.
- **A rede não sofre com as 48 features como os mínimos quadrados:** no WIN, os mínimos quadrados ficam 1,84 ponto abaixo do HAR (erro-padrão de 0,56); a rede, com 2.501 parâmetros e a parada na 24ª época, erra menos que o HAR em 7 de 10 pregões.

### A2. Rede de várias camadas (notebook, seção 2)
- **A ordenação não muda:** AUC de 0,6768 (WDO) e 0,6832 (WIN), contra 0,6743 a 0,6773 e 0,6796 a 0,6810 das logísticas e da floresta.
- **As probabilidades melhoram no WIN e pioram no WDO:** no WIN, o log-loss da rede (0,6414) fica 0,0035 abaixo do da logística com 48 features (erro-padrão de 0,0017) e abaixo do da floresta (0,6422); no WDO, 0,0070 acima (0,6576, erro-padrão de 0,0041).
- **A validação para cedo:** no WDO, o log-loss de validação é mínimo na 2ª época; no WIN, fica entre 0,6433 e 0,6462 nas 10 primeiras. Com 45.569 parâmetros e pouco sinal, a rede tira o que há nos dados em poucas passagens.

### A3. Ajuste e regularização (notebook, seção 3)
- **Com a parada antecipada, a regularização quase não importa:** escolhendo a época nos 5 últimos pregões, as cinco variantes (sem regularização, ridge com λ = 0,001, 0,01 e 0,1 e dropout de 0,4) ficam entre 19,35% e 19,53% no teste do WDO e entre 16,23% e 16,64% no WIN.
- **Sem a parada, a regularização importa:** depois de 60 épocas, a rede sem regularização cai para 16,21% (WDO) e 12,53% (WIN); com dropout, fica em 19,06% e 16,00%; com ridge λ = 0,1, em 19,36% e 16,19%. O ridge fraco (λ = 0,001) quase não segura.
- **Os minutos sorteados são otimistas:** estimam R² de 25,25% a 25,86% no WDO e de 30,22% a 30,91% no WIN, contra 19,29% a 19,59% e 15,78% a 16,32% no teste com a época escolhida por eles. As épocas escolhidas são, em geral, mais tardias; no WIN, o teste fica menor com elas nas cinco variantes, e no WDO, praticamente igual.

![Ajuste da rede de camada única](../figures/ch10_ajuste.png)

### A4. A autorregressão (notebook, seção 4)
- **Por mínimos quadrados, a autorregressão piora com a janela:** com L = 5, 30 e 60, o R² no teste vai de 17,28% para 16,14% e 14,02% no WDO e de 15,22% para 9,45% e 7,78% no WIN; a validação mostra a mesma queda.
- **O ridge corrige:** com λ = 10.000, 18,48% e 18,47% no WDO e 15,24% e 14,58% no WIN, com L = 30 e 60.
- **O horário ajuda pouco:** com L = 5, de 17,16% para 17,28% (WDO) e de 14,76% para 15,22% (WIN).
- **O HAR da amplitude, com 4 parâmetros, ganha de todas:** 19,36% e 16,39%, contra no máximo 18,48% e 15,24%.

### A5. Rede recorrente (notebook, seção 5)
- **A RNN ganha da autorregressão por mínimos quadrados e empata com a com ridge:** com L = 5, 30 e 60, 18,49%, 18,92% e 18,92% no teste do WDO e 15,44%, 15,18% e 15,18% no WIN. Os pesos compartilhados mantêm os mesmos 248 parâmetros em qualquer L.
- **De 30 para 60 minutos, a RNN não muda:** o R² de validação e o de teste são os mesmos até a segunda casa decimal. Os minutos de 31 a 60 atrás não chegam à previsão.
- **A autorregressão não linear do lab fica abaixo da linear no WDO** (16,43% contra 17,28%) e empata no WIN (15,37% contra 15,22%); isso sugere que a vantagem da RNN sobre a autorregressão por mínimos quadrados vem dos pesos compartilhados, e não da não linearidade.
- **A média das sementes ajuda:** com L = 30, as sementes vão de 18,52% a 18,70% no WDO e de 14,22% a 15,17% no WIN; a média das 5 dá 18,92% e 15,18%, acima da melhor semente.
- **A validação do lab nas janelas** (20% sorteadas) estima R² de 24,64% e 29,36%, contra 18,76% e 15,41% no teste com a época escolhida por ela; a época quase não muda (40 contra 34 no WDO, no fim da grade, e 36 contra 37 no WIN).

### A6. LSTM (notebook, seção 6)
- **A LSTM usa a janela mais longa:** de 30 para 60 minutos, o R² no teste vai de 18,73% para 18,89% (WDO) e de 15,72% para 15,71% (WIN), e o de validação também muda.
- **Contra a RNN com a mesma janela, cada ativo dá um resultado:** no WDO, a LSTM fica abaixo em todos os L (18,06%, 18,73% e 18,89%, contra 18,49%, 18,92% e 18,92%); no WIN, acima em todos (15,84%, 15,72% e 15,71%, contra 15,44%, 15,18% e 15,18%).
- **A validação ordena as duas ao contrário do teste nos dois ativos:** no WDO, a LSTM tem R² de validação maior (15,34% e 15,31% com L = 30 e 60, contra 14,95%); no WIN, menor (21,75% e 21,80%, contra 22,52%).
- **A LSTM para mais cedo:** de 9 a 27 épocas, contra 34 a 37 da RNN.

### A7. Comparação no teste (notebook, seção 7)

| Diferença de R² no teste (pontos) | WDO | WIN |
|---|---|---|
| RNN − AR com ridge | +0,44 (erro-padrão 0,48; 6 de 10 pregões) | −0,04 (0,49; 4 de 10) |
| LSTM − AR com ridge | +0,25 (0,54; 6 de 10) | +0,49 (0,33; 6 de 10) |
| LSTM − RNN | −0,19 (0,16; 4 de 10) | +0,52 (0,35; 7 de 10) |
| RNN − HAR da amplitude | −0,44 (0,60; 3 de 10) | −1,21 (0,31; 2 de 10) |
| LSTM − HAR da amplitude | −0,63 (0,66; 4 de 10) | −0,68 (0,34; 4 de 10) |
| AR com ridge − HAR da amplitude | −0,88 (0,47; 4 de 10) | −1,17 (0,35; 3 de 10) |

Cada família com as escolhas da validação: no WDO, a autorregressão com ridge com L = 30 (λ = 10.000), a RNN e a LSTM com L = 30; no WIN, a autorregressão com L = 5 (λ = 1), a RNN e a LSTM com L = 60. Os pregões são aqueles em que o primeiro modelo erra menos.
- **RNN × autorregressão:** empate nos dois ativos, como no exemplo da NYSE do livro.
- **LSTM × RNN:** as diferenças ficam abaixo de 2 erros-padrão e mudam de sinal de um ativo para o outro.
- **Nenhum modelo de sequência passa o HAR da amplitude**, e, no WIN, as diferenças chegam a 2 erros-padrão ou mais. A autorregressão não linear é a pior no WDO: 2,93 pontos abaixo do HAR (erro-padrão de 0,65), sem errar menos que ele em nenhum pregão.

![R² conforme o tamanho da janela](../figures/ch10_janela.png)

### A8. A memória de cada modelo (notebook, seção 8)

| % do peso nos últimos minutos (WDO / WIN) | 1 minuto | 5 minutos | 10 minutos | 30 minutos |
|---|---|---|---|---|
| RNN | 25,9 / 49,2 | 76,7 / 90,2 | 93,2 / 98,7 | 99,9 / 100,0 |
| LSTM | 17,5 / 27,5 | 49,0 / 74,0 | 68,7 / 91,3 | 94,5 / 99,8 |
| Autorregressão com ridge | 9,5 / 7,7 | 25,0 / 23,0 | 36,1 / 32,0 | 66,3 / 66,1 |
| HAR da amplitude | 26,9 / 36,2 | 63,9 / 70,4 | 71,1 / 76,3 | 100,0 / 100,0 |

- **A RNN olha quase só para os últimos minutos**, e por isso as janelas de 30 e 60 minutos dão a mesma RNN. Isso não é só uma limitação da arquitetura (o gradiente que some): ajustada para a volatilidade dos próximos 30 minutos, a mesma RNN deixa só 57,0% do peso nos últimos 10 minutos no WDO ([A10](#a10-volatilidade-dos-próximos-15-e-30-minutos-notebook-seção-10)).
- **A LSTM lembra mais**, e fica entre a RNN e a autorregressão com ridge, que deixa só 66,3% e 66,1% do peso nos últimos 30 minutos. O peso além de 30 minutos não melhora a previsão: com o ridge, passar de L = 30 para 60 deixa o R² no teste em 18,48% e 18,47% no WDO e o leva de 15,24% para 14,58% no WIN ([A4](#a4-a-autorregressão-notebook-seção-4)).
- **O HAR combina peso alto nos últimos minutos com uma média dos últimos 30**, e é ele que prevê melhor.

![Peso acumulado das defasagens](../figures/ch10_memoria.png)

### A9. Dupla descida (notebook, seção 9)
- **O formato do livro aparece:** o erro de teste dispara em d = 20 (mediana de 9,426 na simulação, 1.745,8 no WDO e 1.110,3 no WIN) e volta a cair para d > 20 (até 0,774, 59,0 e 50,5).
- **A segunda descida não chega ao melhor modelo com poucos graus de liberdade:** na simulação, a melhor spline tem d = 7 (0,141); nos dados, o melhor é a reta (9,659 no WDO e 15,104 no WIN), e a interpolação de norma mínima erra mais que prever a média (variância do alvo de 10,219 e 16,347).
- **Com pouco sinal, interpolar é sobreajuste:** nos dados, a spline com d = 60 não erra menos que a reta em nenhum dos 100 sorteios, contra 17% na simulação.

![Dupla descida com splines naturais](../figures/ch10_dupla_descida.png)

### A10. Volatilidade dos próximos 15 e 30 minutos (notebook, seção 10)

| R² no teste (%) | WDO, 15 min | WDO, 30 min | WIN, 15 min | WIN, 30 min |
|---|---|---|---|---|
| HAR da amplitude | 58,37 | 61,77 | 40,16 | 39,33 |
| HAR + horário em faixas (o das redes) | 58,72 | 62,47 | 44,33 | 47,21 |
| HAR + horário curvo (cap. 7) | 58,54 | 62,00 | 44,51 | 45,81 |
| Melhor extensão linear do HAR (seção 10.1) | 59,06 | 62,41 | 44,76 | 47,76 |
| Autorregressão linear, janela de 60 minutos, com ridge (seção 10.1) | 57,34 | 61,26 | 34,87 | 41,71 |
| RNN, L = 60 | 54,73 | 61,34 | 42,96 | 50,85 |
| LSTM, L = 60 | 56,14 | 54,83 | 45,60 | 52,28 |

- **No WIN, em 30 minutos, as redes passam no teste todos os modelos lineares:** sobre o HAR com o horário em faixas, a mesma informação de horário que elas recebem, a LSTM ganha 5,07 pontos (erro-padrão de 1,43) e a RNN, 3,64 (erro-padrão de 1,83), as duas com erro menor em 9 de 10 pregões. A QLIKE confirma: a da LSTM fica 0,044 abaixo da do HAR (erro-padrão de 0,010), menor em todos os 10 pregões, enquanto o horário quase não a muda. A validação vai na mesma direção (69,27% e 68,50%, contra 65,31%). Em 15 minutos, a vantagem some (+1,26 ponto da LSTM, erro-padrão de 1,27).
- **No WDO, as redes perdem:** em 15 minutos, a RNN fica 3,64 pontos abaixo do HAR e a LSTM, 2,23 (erros-padrão de 0,88 e 0,85; erro menor em 1 e 2 de 10 pregões). Em 30, a RNN empata (−0,43 ponto), e a LSTM cai 6,94 pontos, com uma das 5 sementes em 37,70%.
- **O ganho no WIN não vem de um resumo a mais no HAR:** somar ao HAR com o horário curvo as médias da amplitude de 60 minutos e do pregão, as médias do volume, as médias de 1 a 60 minutos de todas as séries das janelas ou o retorno com sinal, ou passá-lo para a escala log, leva o teste a no máximo 47,76% (o HAR multiplicativo do cap. 7 tem 48,3%). O retorno com sinal até piora o teste (38,25%), embora melhore a validação em três dos quatro casos.
- **Nem da memória longa:** com o horizonte, todos os modelos olham mais para trás (nos últimos 10 minutos, a LSTM do WDO deixa 68,7% do peso no alvo de 1 minuto e 27,6% no de 30; a RNN, 93,2% e 57,0%), mas a RNN do WIN, que deixa 99,7% do peso nos últimos 30 minutos, também passa os modelos lineares ali.
- **Vem de ponderar os minutos da janela com pesos flexíveis, e não há evidência de que precise da não linearidade:** a autorregressão linear com as mesmas entradas das redes tem, no WIN em 30 minutos, R² de validação de 69,02% (mínimos quadrados) e 69,16% (ridge), no nível das redes (69,27% e 68,50%). No teste, cai para 26,49% e 41,71%. Da validação para o teste, a autorregressão com ridge vai de 69,16% para 41,71%, bem mais que a queda da RNN (de 69,27% para 50,85%), da LSTM (de 68,50% para 52,28%) e do HAR com faixas (de 65,31% para 47,21%). Com 307 coeficientes livres, ela depende muito do λ (no teste, de 29,85% com λ = 1 a 49,97% com λ = 10.000; a validação escolhe λ = 10). As redes, com pesos compartilhados e parada antecipada, estimam a relação de forma mais estável. No WDO, com λ = 10.000, a autorregressão fica no nível do HAR (57,34% e 61,26%); por mínimos quadrados, fica em 11,84% e −4,61%, pior que prever a média do treino em 30 minutos, depois de 40,10% e 44,03% na validação. A grade do ridge mostra que o problema é a variância dos coeficientes: no WDO em 30 minutos, o teste vai de −0,42% com λ = 1 a 61,26% com λ = 10.000.
- **LSTM × RNN segue sem vencedor:** a LSTM fica acima em três dos quatro casos (até +2,64 pontos) e 6,51 abaixo no WDO em 30 minutos (erro-padrão de 2,37).

### A11. Dimensionamento pela volatilidade (notebook, seção 10.3)

| Próximos 30 minutos, no teste (WDO / WIN) | Variação do risco: desvio-padrão de log ρ (%) | Nível em relação ao planejado (%) | Minutos com risco acima do dobro do planejado (%) |
|---|---|---|---|
| Tamanho fixo | 42,98 / 43,66 | +28,69 / +6,61 | 15,25 / 6,76 |
| Só o horário curvo | 35,37 / 32,67 | +28,57 / +6,58 | 9,56 / 3,65 |
| HAR da amplitude | 27,50 / 30,77 | +6,21 / +5,00 | 1,65 / 3,09 |
| HAR + horário curvo (cap. 7) | 27,30 / 29,78 | +7,00 / +5,17 | 1,69 / 2,00 |
| RNN | 28,74 / 28,21 | +7,75 / +4,46 | 2,31 / 1,98 |
| LSTM | 30,95 / 27,99 | +5,78 / +4,88 | 2,63 / 2,00 |

- **Dimensionar pelo HAR deixa o risco muito mais estável que o tamanho fixo:** nos dois horizontes, a variação do risco cai de 42,98% a 47,66% para 27,50% a 33,78% (de 12,89 a 15,88 pontos, com erros-padrão de 2,01 a 2,70).
- **E acompanha o nível do mercado:** com tamanho fixo, o risco típico do WDO no teste ficou 28,66% (15 minutos) e 28,69% (30) acima do planejado, que é quanto a volatilidade típica do WDO subiu do treino para o teste; com o HAR, que usa a amplitude dos últimos minutos, 4,85% e 6,21%. Só o horário não resolve isso (28,56% e 28,57%), porque não acompanha o nível do dia.
- **Os estouros grandes caem:** no WDO em 15 minutos, o risco passou do dobro do planejado em 18,15% dos minutos com tamanho fixo e em 2,38% com o HAR.
- **As redes dimensionam melhor no WIN e pior no WDO, como no R²:** no WIN em 30 minutos, tiram 2,56 (RNN) e 2,78 pontos (LSTM) da variação do HAR (erros-padrão de 0,58 e 0,52), contra 0,99 do horário curvo (erro-padrão de 0,59); no WDO, aumentam a variação de 1,06 a 3,45 pontos.
- **Por horário:** com tamanho fixo, a primeira hora do WDO carrega quase o dobro do risco planejado; com o HAR, todas as faixas ficam muito mais perto do planejado. No WIN, todas as regras ficam acima do planejado entre 9h30 e 10h.

![Risco realizado em relação ao planejado, por faixa de horário](../figures/ch10_dimensionamento.png)

---

## Apêndice técnico

**Dados.** `src/dataset.py`: `carregar_ampliado()`, com `CANDIDATAS` (45 features), `EXTRAS`, `HAR_AMP` e o grupo de horário de `GRUPOS`. No treino, 12.431 minutos de WDO e 12.315 de WIN; no teste, 5.628 e 5.554. Janelas por `src/redes.py` (`janelas`), dentro dos trechos de `src/features.py` (`trading_segments`).

**Modelos e métodos.**

| Seção | Método | Implementação |
|---|---|---|
| A1 | Rede de camada única | `Densa(48, (50,), (0.4,))` de `src/redes.py`; mínimos quadrados (`LinearRegression`); `Lasso` com α de 0,003 a 0,3 nas features padronizadas; erro-padrão da diferença de R² por bootstrap de pregões |
| A2 | Rede de várias camadas | `Densa(48, (256, 128), (0.4, 0.3))` com perda logística (`BCEWithLogitsLoss`); `LogisticRegression(C=1e6)`; `RandomForestClassifier` com 300 árvores e a configuração do cap. 8; diferença de log-loss por minuto com bootstrap de pregões |
| A3 | Ajuste e regularização | `weight_decay` do Adam (ridge) de 0,001 a 0,1 e dropout de 0,4; previsões a cada época (`treinar(..., avaliar=...)`) |
| A4 | Autorregressão | janelas achatadas com o horário: `LinearRegression` e `Ridge` com λ de 1 a 100.000 nas colunas padronizadas |
| A5 | Rede recorrente | `Recorrente("rnn", 5, 12, 7, 0.1)` (`nn.RNN` com tanh); autorregressão não linear `Densa(5L + 7, (32,), (0.5,))`; validação do lab em 20% das janelas sorteadas |
| A6 | LSTM | `Recorrente("lstm", 5, 12, 7, 0.1)` (`nn.LSTM`) |
| A7 | Comparação | L e λ escolhidos pela validação; diferença de R² com bootstrap de pregões (2.000 reamostragens) e pregões com erro menor |
| A8 | Memória | `torch.autograd` (derivada da previsão em relação às janelas completas do teste, L = 60, média das 5 sementes); coeficientes padronizados do `Ridge`; pesos implícitos do HAR |
| A9 | Dupla descida | `NaturalSpline(df=d)` do ISLP e `numpy.linalg.pinv`, com d de 1 a 60, 20 pontos e 100 sorteios em paralelo |
| A10 | Horizontes | alvos `vol_fwd_15` e `vol_fwd_30` (`src/dataset.py`); RNN e LSTM com L = 60 por `ajustar_sequencias(..., jan, ys)`; horário curvo por `NaturalSpline` do minuto, com 2 (WDO) e 8 (WIN) graus de liberdade; QLIKE = log f + σ²/f, com piso de 0,1 bp; HAR em log com a correção de Duan; autorregressão com a janela achatada por `LinearRegression` e `Ridge` (λ de 1 a 100.000, escolhido na validação); memória por `torch.autograd`, como em A8 |
| A11 | Dimensionamento | ρ = volatilidade realizada ÷ prevista, com piso de 0,1 bp; nível planejado = média de log ρ no treino; erro-padrão da diferença de desvio-padrão de log ρ por bootstrap de pregões (2.000 reamostragens) |

**Bibliotecas.** PyTorch 2.15.0 (CPU), ISLP 0.6.0, scikit-learn 1.9.1, scipy 1.16.3, joblib 1.6.0, numpy 2.5.5, pandas 2.3.3, matplotlib 3.11.2. Sementes fixas em todos os sorteios. As redes são ajustadas em paralelo (`joblib`), uma por processo, com um núcleo cada (`torch.set_num_threads(1)`).

**Verificações feitas.**
- `tests/test_redes.py`: as janelas ficam em ordem no tempo, não atravessam trechos de negociação e marcam as posições que faltam; o número de parâmetros da rede densa segue a conta do livro; a RNN e a LSTM aprendem uma autorregressão de ordem 1 simulada, com R² perto do máximo teórico; o ajuste é reproduzível com a mesma semente; parar na época e de um ajuste mais longo dá a mesma rede que ajustar e épocas, o que o notebook usa para ler o teste época a época; a classificação devolve probabilidades.
- O HAR da amplitude por mínimos quadrados reproduz o R² no teste dos caps. 6 a 9 (19,36% no WDO e 16,39% no WIN).
- Cinco execuções completas do notebook dão as mesmas saídas nas seções 1 a 9; a seção 10 dá as mesmas saídas nas duas últimas e num protótipo separado.
- Todas as escolhas usam só o treino; o teste só entra nas tabelas de resultado e nas curvas por época, que servem só para conferir.
- Escolhas no limite das grades: a validação da rede de várias camadas no WDO para na 2ª época de 60; a validação do lab da RNN no WDO escolhe a 40ª época, a última; e o λ do ridge da autorregressão com L = 5 no WIN é o menor da grade (1), praticamente sem penalidade. As demais escolhas ficam no interior.

**Reprodução.**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # uma vez
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

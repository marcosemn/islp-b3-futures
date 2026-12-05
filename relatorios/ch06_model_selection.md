# Cap. 6: Seleção de modelos lineares e regularização aplicadas a WDO e WIN

**Amostra:** 32 pregões, de 20/10 a 04/12/2026, barras de 1 minuto do vencimento principal de WDO e WIN. Todas as escolhas usam o treino (20/10 a 19/11, 22 pregões); o teste (23/11 a 04/12, 10 pregões) só confere. **Versão:** 05/12/2026. **Detalhamento e código:** [notebook do cap. 6](../notebooks/ch06_model_selection.ipynb). **Dados:** pregões e hashes em [dados_usados.csv](dados_usados.csv). **Conceitos:** [glossário](../GLOSSARIO.md#seleção-e-regularização-islp-cap-6).

---

## Perguntas respondidas

**1. Com dezenas de features candidatas, dá para prever a intensidade do próximo minuto melhor que o HAR do cap. 4?**
Sim. Com 45 candidatas, todos os métodos do capítulo, de mínimos quadrados ao lasso, têm R² no teste de 19,0% a 19,3% (WDO) e de 15,3% a 16,2% (WIN), contra 17,8% e 12,9% do HAR. Sorteando pregões do teste, as diferenças ficam de 2,4 a 7,1 erros-padrão. O ganho vem das features novas, principalmente da amplitude do minuto e da agitação recente do outro ativo, e não do método: mínimos quadrados com as 45 já leva quase todo ele ([A1](#a1-as-candidatas-e-as-referências) e [A8](#a8-comparação-final)).

**2. Seleção e regularização acham sinal na direção do próximo minuto?**
Não. Mínimos quadrados com as 45 candidatas tem R² no teste de −0,86% (WDO) e −2,60% (WIN). Escolhidos por validação cruzada, o lasso, o ridge e a seleção passo a passo ficam sem features, ou com pesos desprezíveis, e o R² fica perto de zero ([A3](#a3-seleção-passo-a-passo), [A5](#a5-lasso) e [A8](#a8-comparação-final)).

**3. Os critérios de escolha do livro funcionam nestes dados?**
Em parte. Na intensidade, Cp, AIC, BIC, R² ajustado e validação cruzada escolhem tamanhos diferentes com resultados quase iguais no teste. Na direção, Cp e R² ajustado escolhem de 18 a 27 features que pioram o teste: a penalidade deles vale para um modelo escolhido de antemão, não para o melhor de dezenas de tentativas. A validação cruzada por blocos de pregões, que refaz a seleção em cada fold, é a recomendada ([A2](#a2-melhor-subconjunto-e-critérios) e [A3](#a3-seleção-passo-a-passo)).

---

## Premissas

1. **Os mesmos dados dos capítulos 2 a 5.** As linhas e a divisão por data são as mesmas; `carregar_ampliado()` (em `src/dataset.py`) acrescenta 36 features às 9 de sempre. Todas são conhecidas no fechamento do minuto t, e as médias e somas móveis só usam o próprio pregão. *Verificado:* um teste automático muda todos os negócios depois de um minuto e confere que nenhuma feature até esse minuto muda; uma versão com média móvel centrada, que olha o futuro, é pega pelo teste.
2. **Dois alvos do minuto seguinte:** a intensidade (`abs_fwd`, \|retorno\| em bps), em que os capítulos anteriores acharam sinal, e a direção (`fwd`), em que não acharam.
3. **Toda escolha (tamanho, λ, número de componentes) usa só o treino**, com três esquemas de validação cruzada: 10-fold com minutos sorteados (o do livro), 5-fold com blocos de pregões (o recomendado) e walk-forward a partir do 11º pregão. A seleção é refeita dentro de cada fold.
4. **O R² de validação é a média do R² de cada fold**, com o chute de cada fold sendo a média do seu pedaço de ajuste, para que um pregão mais agitado não pese mais. O erro-padrão da regra de um erro-padrão é o desvio-padrão entre folds dividido por √k.
5. **Regularização com features padronizadas** no pedaço de ajuste e intercepto sem penalidade. O λ do ridge é por observação; o do lasso segue a grade do glmnet (60 valores, do λ que zera tudo até 1/10.000 dele).
6. **O melhor subconjunto usa 12 features escolhidas de antemão** e só o alvo de intensidade: com as 45, seriam 35 trilhões de modelos.
7. **Nas seções de poucos dados e de alta dimensão, o R² no teste usa a média do treino inteiro como referência**, para que tamanhos de treino diferentes sejam medidos com a mesma régua.
8. **Na alta dimensão, o lasso usa uma grade mais curta** (20 valores, até 1/100 do λ máximo) e a tolerância padrão do scikit-learn; com milhares de colunas, o caminho completo levaria minutos.

---

## Achados

### A1. As candidatas e as referências
- **As 45 candidatas se repetem muito:** 4 pares com correlação acima de 0,9 em cada ativo (`imbalance` × `imbalance_sem_diretos`, `log_vol` × `log_negocios`, `media_30` × `media_60`, `media_15` × `media_30`) e 12 (WDO) e 13 (WIN) features com VIF acima de 10.
- **Na intensidade, mínimos quadrados com as 45 já passa o HAR:** 19,1% (WDO) e 15,3% (WIN) de R² no teste, contra 17,8% e 12,9%. O HAR e as 9 features reproduzem os números dos caps. 2 e 4.
- **Na direção, as 45 pioram:** o R² no treino sobe para 0,99% e 1,54%, e o do teste cai para −0,86% e −2,60%.

### A2. Melhor subconjunto e critérios
- **Quase todo o ganho vem de 2 features:** o melhor modelo com 1 feature usa `media_30`; com 2, `media_30` e `amplitude`, nos dois ativos. No WIN, os melhores modelos de cada tamanho não são encaixados (o de 9 features tira `log_negocios`, que estava no de 8).
- **Os critérios discordam no tamanho, não no resultado:** Cp e AIC escolhem 8 (WDO) e 9 (WIN) features; o BIC, 4 e 6; o R² ajustado, 9 e 10; a validação cruzada, de 6 a 10. No teste, todos ficam entre 18,2% e 18,6% (WDO) e entre 15,4% e 15,6% (WIN).
- **A regra de um erro-padrão, com blocos de pregões, escolhe 1 feature no WDO e 2 no WIN**, porque o erro-padrão entre blocos é grande; no WDO, isso custa 1,8 ponto no teste.

![Melhor subconjunto: R² dos 4.095 modelos, critérios e validação cruzada](../figures/ch06_melhor_subconjunto.png)

### A3. Seleção passo a passo
- **Para a frente e para trás chegam quase aos mesmos modelos;** quando os conjuntos diferem, o RSS fica a menos de 0,6% um do outro. A ordem de entrada é `media_30` e `amplitude` nos dois ativos; o \|retorno\| atual não está entre as 12 primeiras.
- **Intensidade:** a validação cruzada escolhe de 6 a 12 features, com R² no teste de 18,9% a 19,1% (WDO) e de 15,4% a 15,5% (WIN).
- **Direção:** Cp e R² ajustado escolhem 23 e 27 features (WDO) e 18 e 20 (WIN), com R² no teste de −0,68% a −2,64%. A validação cruzada escolhe de 0 a 3 features, e a regra de um erro-padrão, nenhuma.
- **Minutos sorteados estimam R² acima dos blocos** (21,8% contra 21,2% no WDO e 24,9% contra 23,5% no WIN, na intensidade), com um vazamento menor que o do KNN do cap. 5.

![Seleção para a frente: R² de validação e de teste conforme o número de features](../figures/ch06_stepwise.png)

### A4. Ridge
- **Padronizar é obrigatório:** sem padronização, medir o horário em horas em vez de minutos muda o coeficiente de outra feature (`media_30`, de 0,0299 para 0,0324).
- **Na intensidade, o ridge ganha pouco de mínimos quadrados:** λ de 0,13 a 0,27, coeficientes com 48% a 72% do tamanho de mínimos quadrados e R² no teste de 19,3% (WDO) e 15,9% a 16,0% (WIN), contra 19,1% e 15,3%.
- **Na direção, o ridge praticamente desliga as features** (0% a 10% do tamanho de mínimos quadrados), e o R² no teste fica entre −0,26% e +0,09%.

### A5. Lasso
- **Na intensidade, o lasso iguala o ridge com menos features:** com λ escolhido por blocos, 18 features (WDO) e 12 (WIN), com R² no teste de 19,2% e 16,2%. Com a regra de um erro-padrão, sobram 5 ou 6 features, que perdem de 0,7 a 2,6 pontos.
- **As features que lideram:** `amplitude` e `media_30` nos dois ativos, seguidas de `amplitude_l1` e `media_30_outro` (WDO) e de `amplitude_l2` e `faixa_2` (WIN). O \|retorno\| atual fica de fora.
- **Entre features correlacionadas, o lasso escolhe um representante:** no WDO, `media_15` entra primeiro no caminho, mas `media_30` fica com quase todo o peso; do par `log_vol` × `log_negocios`, só `log_negocios` entra.
- **Só o núcleo é estável:** com o mesmo λ, 9 das 18 features do WDO e 7 das 12 do WIN entram nos 5 folds de blocos; as de menor peso entram e saem.
- **Na direção, o lasso não acha nada:** no WIN, todos os esquemas escolhem o modelo sem features; no WDO, 0 a 6 features, com R² no teste de 0,00% a 0,04%.

![Caminhos dos coeficientes do ridge e do lasso](../figures/ch06_caminhos.png)

![R² de validação e de teste conforme λ](../figures/ch06_cv_lambda.png)

### A6. PCR e PLS
- **As 45 features se resumem em poucas direções:** a 1ª componente principal (24% a 25% da variância) é o nível de agitação; a 2ª, o movimento com sinal, com o outro ativo em sentido oposto.
- **Na PCR, a 1ª componente já faz quase todo o trabalho:** só com ela, o R² no teste é de 19,2% (WDO) e 14,0% (WIN). A validação cruzada escolhe de 34 a 40 componentes, e o PLS de 2 a 6, e os dois chegam a 19,0% (WDO) e de 14,8% a 15,4% (WIN) no teste, como mínimos quadrados com as 45.

![PCR e PLS: R² conforme o número de componentes](../figures/ch06_pcr_pls.png)

### A7. Poucos dados e alta dimensão
- **Com poucos pregões, a regularização importa:** com 2 pregões de treino, mínimos quadrados com as 45 tem R² no teste de −4,2% (WDO) e −5,8% (WIN); o ridge, 10,1% e 7,7%; o lasso, 13,6% e 2,4%. O melhor é o HAR, com 3 features: 15,5% e 13,1%. A partir de 10 pregões, as 45 features passam o HAR.
- **Na direção, ridge e lasso ficam perto de zero em todos os tamanhos de treino** (de −0,22% a +0,10%), enquanto mínimos quadrados com as 45 chega a −22,5%.
- **Com p perto de n, mínimos quadrados decora o treino:** com 3 pregões (~1.700 minutos) e colunas de ruído, o R² no treino vai a 99,95% (WDO) e o do teste a −3.478%; o R² ajustado não avisa.
- **O lasso funciona com mais features que minutos:** com 4.045 features, das quais 4.000 de ruído, o R² no teste fica em 8,1% (WDO) e 11,6% (WIN), contra 11,1% e 12,6% sem ruído, e no máximo 5 colunas de ruído entram.

![Poucos dados: R² no teste conforme o número de pregões de treino](../figures/ch06_poucos_dados.png)

![Alta dimensão: mínimos quadrados e lasso com colunas de ruído](../figures/ch06_alta_dimensao.png)

### A8. Comparação final
- **Na intensidade, todos os métodos com as 45 candidatas passam o HAR** por 1,2 a 1,6 ponto (WDO) e 2,3 a 3,3 pontos (WIN), de 2,4 a 7,1 erros-padrão por bootstrap de pregões do teste. O melhor é o ridge no WDO (19,3%) e o lasso no WIN (16,2%); entre si, os métodos ficam a até 0,4 ponto (WDO) e 1,0 ponto (WIN).
- **Na direção, só mínimos quadrados com as 45 se afasta do HAR:** perde 0,99 ponto (WDO) e 2,25 pontos (WIN), 2,2 e 3,3 erros-padrão.

---

## Apêndice técnico

**Dados.** `src/dataset.py`: `carregar_ampliado()` e `montar_ampliado()`, com as 45 candidatas em `CANDIDATAS` (por grupo em `GRUPOS`). No treino, 12.431 minutos de WDO e 12.315 de WIN; no teste, 5.628 e 5.554. As features do outro ativo são as do mesmo minuto; minutos sem negócio no outro ativo ficam com retorno e desequilíbrio zero e com a última média do dia.

**Modelos e métodos.**

| Seção | Método | Implementação |
|---|---|---|
| A2 | Melhor subconjunto | `melhor_subconjunto` (`src/selecao.py`): RSS de cada subconjunto pela matriz X'X, somada uma vez; 4.095 modelos por ativo |
| A2, A3 | Cp, AIC, BIC, R² ajustado | fórmulas do ISLP (6.2 a 6.4), com $\hat\sigma^2$ do modelo completo |
| A3 | Seleção para a frente e para trás | `stepwise_frente`, `stepwise_tras` (`src/selecao.py`) |
| A4 | Ridge | `ridge_caminho`: decomposição SVD de X padronizado, 50 λ de $10^{-4}$ a $10^4$ |
| A5 | Lasso | `lasso_path` do scikit-learn sobre X padronizado, 60 λ; aviso de não convergência tratado como erro |
| A6 | PCR e PLS | `pcr` (SVD) e `pls` (NIPALS com uma resposta) |
| A2 a A6 | Validação cruzada | `curva_cv`, `resumo_cv` e `regra_1ep` (`src/validacao.py`); 10-fold com minutos sorteados, 5-fold com blocos de pregões, walk-forward a partir do 11º pregão |
| A8 | Erro-padrão das diferenças | bootstrap dos 10 pregões do teste, 2.000 sorteios |

**Bibliotecas.** scikit-learn 1.9.1, numpy 2.5.5, pandas 2.3.3, matplotlib 3.11.2. Sementes fixas em todos os sorteios.

**Verificações feitas.**
- Testes automáticos (`tests/test_selecao.py`): o melhor subconjunto bate com a força bruta em todos os tamanhos; o 1º passo da seleção para a frente é a feature mais correlacionada com y; ridge e PLS batem com o scikit-learn; a PCR com todas as componentes é mínimos quadrados; o AIC escolhe o mesmo modelo que o Cp.
- Teste de vazamento das features (`tests/test_dataset.py`) e teste de mutação com uma média móvel centrada.
- O HAR e as 9 features reproduzem os R² no teste dos caps. 2 e 4 (17,77% e 12,94%; 14,15% e 9,71%).
- Todas as escolhas usam só o treino; no walk-forward, só os pregões anteriores ao validado.

**Reprodução.**
```bash
python -m src.executar   # testes, pipeline, comparação com o manifesto e os notebooks
```

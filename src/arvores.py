"""Poda por complexidade de custo (ISLP 8.1.1) a partir de uma árvore do scikit-learn já crescida.

O scikit-learn poda com `ccp_alpha`, mas cada valor de α exige crescer a árvore de novo. Aqui, a árvore
cresce uma vez, e a poda pelo elo mais fraco (weakest link) dá, para cada nó interno, o α a partir do qual
ele vira folha. Com isso, as previsões de todas as subárvores da sequência saem de um único ajuste, o que
torna barata a validação cruzada de α. A medida de custo é a do scikit-learn: R(t) = impureza(t) × n(t) / N,
ou seja, o α daqui é o α do livro dividido pelo número de observações."""

from __future__ import annotations

import numpy as np


def _estrutura(arvore):
    t = arvore.tree_
    esq, dir_ = t.children_left, t.children_right
    internos = np.flatnonzero(esq != -1)
    # o construtor em profundidade do scikit-learn numera os nós em pré-ordem: o filho da esquerda vem logo depois do pai
    assert np.all(esq[internos] == internos + 1), "a árvore precisa ser crescida em profundidade (sem max_leaf_nodes)"
    pai = np.full(t.node_count, -1)
    pai[esq[internos]] = internos
    pai[dir_[internos]] = internos
    return t, esq, dir_, internos, pai


def alfas_de_corte(arvore) -> np.ndarray:
    """Para cada nó, o α a partir do qual ele vira folha na poda pelo elo mais fraco: 0 para as folhas e
    infinito para os nós internos que somem junto com um ancestral (nunca viram folha)."""
    t, esq, dir_, internos, pai = _estrutura(arvore)
    R = t.impurity * t.weighted_n_node_samples / t.weighted_n_node_samples[0]
    # custo e número de folhas de cada subárvore, de baixo para cima (os filhos têm número maior que o pai)
    R_sub = np.where(esq == -1, R, 0.0)
    folhas = (esq == -1).astype(float)
    for i in internos[::-1]:
        R_sub[i] = R_sub[esq[i]] + R_sub[dir_[i]]
        folhas[i] = folhas[esq[i]] + folhas[dir_[i]]
    # fim da subárvore de cada nó na pré-ordem: a subárvore de i ocupa os nós i, ..., fim[i] − 1
    fim = np.arange(t.node_count) + 1
    for i in internos[::-1]:
        fim[i] = fim[dir_[i]]
    corte = np.where(esq == -1, 0.0, np.inf)
    ativo = esq != -1
    alfa = 0.0
    while ativo.any():
        g = np.full(t.node_count, np.inf)
        g[ativo] = (R[ativo] - R_sub[ativo]) / (folhas[ativo] - 1)
        no = int(np.argmin(g))                     # o elo mais fraco: o nó cuja poda menos aumenta o custo por folha retirada
        alfa = max(alfa, g[no])
        corte[no] = alfa
        ativo[no:fim[no]] = False                  # o nó e tudo abaixo dele saem da lista de candidatos
        dR, dF = R[no] - R_sub[no], 1 - folhas[no]
        a = pai[no]
        while a != -1:                              # os ancestrais passam a ter o nó como folha
            R_sub[a] += dR
            folhas[a] += dF
            a = pai[a]
    return corte


def prever_podada(arvore, X, alfas, coluna: int = 0) -> np.ndarray:
    """Previsões (n × len(alfas)) das subárvores podadas com cada α. Na regressão, o valor do nó; na
    classificação, a fração da classe `coluna` no nó (a probabilidade estimada)."""
    corte = alfas_de_corte(arvore)
    caminho = arvore.decision_path(X).tocsr()
    caminho.sort_indices()                          # em pré-ordem, número crescente = mais fundo no caminho
    ind, ptr = caminho.indices, caminho.indptr
    valor = arvore.tree_.value[:, 0, coluna]
    pos = np.arange(len(ind))
    saida = []
    for a in np.atleast_1d(alfas):
        # a previsão vem do primeiro nó do caminho que já é folha com esse α
        primeiro = np.minimum.reduceat(np.where(corte[ind] <= a, pos, len(ind)), ptr[:-1])
        saida.append(valor[ind[primeiro]])
    return np.column_stack(saida)


def folhas_podada(arvore, alfas) -> np.ndarray:
    """Número de folhas da subárvore podada com cada α."""
    corte = alfas_de_corte(arvore)
    t, esq, dir_, internos, pai = _estrutura(arvore)
    saida = []
    for a in np.atleast_1d(alfas):
        presente = np.ones(t.node_count, bool)
        for i in range(1, t.node_count):          # os pais vêm antes dos filhos
            p = pai[i]
            presente[i] = presente[p] and corte[p] > a
        saida.append(int(np.sum(presente & (corte <= a))))
    return np.array(saida)

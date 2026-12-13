import numpy as np
import pytest
import torch

from src.redes import Densa, Recorrente, janelas, n_parametros, prever, treinar


def test_janelas_em_ordem_e_sem_atravessar_trechos():
    Z = np.arange(10, dtype=float).reshape(5, 2)          # linha t = (2t, 2t + 1)
    seg = np.array([0, 0, 0, 1, 1])                       # dois trechos: linhas 0-2 e 3-4
    J = janelas(Z, seg, 3)
    assert J.shape == (5, 3, 3)
    # linha 2: as linhas 0, 1 e 2, nessa ordem, todas existentes
    np.testing.assert_array_equal(J[2, :, :2], Z[[0, 1, 2]])
    np.testing.assert_array_equal(J[2, :, 2], [1, 1, 1])
    # linha 1: a primeira posição cairia antes do começo do trecho
    np.testing.assert_array_equal(J[1, 0], [0, 0, 0])
    np.testing.assert_array_equal(J[1, 1:, :2], Z[[0, 1]])
    # linha 4: não pega as linhas do trecho anterior
    np.testing.assert_array_equal(J[4, 0], [0, 0, 0])
    np.testing.assert_array_equal(J[4, 1:, :2], Z[[3, 4]])
    np.testing.assert_array_equal(J[3, :, 2], [0, 0, 1])


def test_densa_conta_parametros_como_o_livro():
    # rede do MNIST do livro (10.2): 784 → 256 → 128 → 10 tem 235.146 parâmetros; aqui a saída é 1
    rede = Densa(784, (256, 128), (0.4, 0.3))
    assert n_parametros(rede) == 784 * 256 + 256 + 256 * 128 + 128 + 128 + 1


def _ar1(n=3000, phi=0.8, semente=0):
    rng = np.random.default_rng(semente)
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = phi * z[t - 1] + rng.normal()
    return z


@pytest.mark.parametrize("tipo", ["rnn", "lstm"])
def test_recorrente_aprende_um_ar1(tipo):
    torch.set_num_threads(1)
    z = _ar1()
    J = janelas(z[:-1, None], np.zeros(len(z) - 1), 3)
    y = z[1:]
    m, _ = treinar(lambda: Recorrente(tipo, 2, 8), [J], y, epocas=15, lote=128, lr=1e-2)
    p = prever(m, [J])
    r2 = 1 - np.mean((y - p) ** 2) / np.var(y)
    assert r2 > 0.55                                      # o melhor possível é φ² = 0,64


def test_treino_reproduzivel_com_a_mesma_semente():
    torch.set_num_threads(1)
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4)).astype(np.float32)
    y = X[:, 0] - X[:, 1] ** 2 + rng.normal(size=300)
    fab = lambda: Densa(4, (16,), (0.2,))
    a, hist_a = treinar(fab, [X], y, epocas=3, lote=64, semente=5, avaliar=lambda m: prever(m, [X]))
    b, hist_b = treinar(fab, [X], y, epocas=3, lote=64, semente=5, avaliar=lambda m: prever(m, [X]))
    c, _ = treinar(fab, [X], y, epocas=3, lote=64, semente=6)
    np.testing.assert_array_equal(prever(a, [X]), prever(b, [X]))
    np.testing.assert_array_equal(hist_a[-1], prever(a, [X]))
    assert not np.allclose(prever(a, [X]), prever(c, [X]))


def test_classificacao_devolve_probabilidades():
    torch.set_num_threads(1)
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 2)).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.normal(size=400) > 0).astype(float)
    m, _ = treinar(lambda: Densa(2, (8,), (0.0,)), [X], y, epocas=20, lote=64, lr=1e-2, perda="logistica")
    p = prever(m, [X], prob=True)
    assert p.min() >= 0 and p.max() <= 1
    assert np.mean((p > 0.5) == y) > 0.85


def test_parar_na_epoca_e_igual_a_ajustar_e_epocas():
    # o notebook lê a previsão da época e num ajuste mais longo no lugar de ajustar de novo por e épocas
    torch.set_num_threads(1)
    rng = np.random.default_rng(3)
    J = rng.normal(size=(400, 6, 3)).astype(np.float32)
    y = J[:, -1, 0] + rng.normal(size=400)
    fab = lambda: Recorrente("lstm", 3, 4)
    _, hist = treinar(fab, [J], y, epocas=5, lote=64, semente=2, avaliar=lambda m: prever(m, [J]))
    curto, _ = treinar(fab, [J], y, epocas=3, lote=64, semente=2)
    np.testing.assert_array_equal(hist[2], prever(curto, [J]))

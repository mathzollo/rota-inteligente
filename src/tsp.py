"""Ordem de visita das entregas de um entregador (variante do Caixeiro Viajante).

Recebe uma matriz de custos M[a][b] (tempo de viagem pelo MENOR caminho do grafo,
calculado com A*). Como o grafo tem mãos únicas, M pode ser assimétrica.

* vizinho_mais_proximo -> heurística construtiva gulosa.
* dois_opt             -> melhoria local (inverte trechos da rota enquanto reduzir o custo).
* held_karp            -> programação dinâmica exata, O(2^n * n^2); usada para n <= LIMITE_EXATO.
"""
from __future__ import annotations

import math

LIMITE_EXATO = 12


def custo_rota(ordem: list, M: dict, dep: int) -> float:
    """Custo de sair do depósito, visitar `ordem` e voltar ao depósito."""
    if not ordem:
        return 0.0
    total = M[dep][ordem[0]]
    for a, b in zip(ordem[:-1], ordem[1:]):
        total += M[a][b]
    return total + M[ordem[-1]][dep]


def vizinho_mais_proximo(nos: list, M: dict, dep: int) -> list:
    restantes = set(nos)
    atual, ordem = dep, []
    while restantes:
        prox = min(restantes, key=lambda x: (M[atual][x], x))
        ordem.append(prox)
        restantes.remove(prox)
        atual = prox
    return ordem


def dois_opt(ordem: list, M: dict, dep: int) -> tuple[list, float]:
    melhor = list(ordem)
    melhor_custo = custo_rota(melhor, M, dep)
    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(len(melhor) - 1):
            for j in range(i + 1, len(melhor)):
                nova = melhor[:i] + melhor[i:j + 1][::-1] + melhor[j + 1:]
                c = custo_rota(nova, M, dep)
                if c < melhor_custo - 1e-9:
                    melhor, melhor_custo, melhorou = nova, c, True
    return melhor, melhor_custo


def held_karp(nos: list, M: dict, dep: int) -> tuple[list, float]:
    """Solução exata por programação dinâmica sobre subconjuntos."""
    n = len(nos)
    if n == 0:
        return [], 0.0
    inf = math.inf
    dp = [[inf] * n for _ in range(1 << n)]
    pai = [[-1] * n for _ in range(1 << n)]
    for j in range(n):
        dp[1 << j][j] = M[dep][nos[j]]
    for mask in range(1, 1 << n):
        for j in range(n):
            if not (mask >> j) & 1 or dp[mask][j] == inf:
                continue
            for k in range(n):
                if (mask >> k) & 1:
                    continue
                nova = mask | (1 << k)
                c = dp[mask][j] + M[nos[j]][nos[k]]
                if c < dp[nova][k] - 1e-12:
                    dp[nova][k] = c
                    pai[nova][k] = j
    cheio = (1 << n) - 1
    fim = min(range(n), key=lambda j: dp[cheio][j] + M[nos[j]][dep])
    custo = dp[cheio][fim] + M[nos[fim]][dep]
    ordem, mask, j = [], cheio, fim
    while j != -1:
        ordem.append(nos[j])
        anterior = pai[mask][j]
        mask ^= 1 << j
        j = anterior
    return ordem[::-1], custo

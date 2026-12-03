"""Algoritmos de busca de caminho em grafos, implementados do zero.

Todos devolvem um `Resultado` com o caminho, o custo (tempo em min e distância
em km) e o número de nós expandidos (medida de esforço da busca).

* BFS      -> menor número de ruas (arestas); ignora pesos, não é ótimo em tempo.
* DFS      -> primeiro caminho encontrado; nem curto nem ótimo (só para comparação).
* Dijkstra -> caminho de menor tempo (ótimo), sem heurística.
* A*       -> caminho de menor tempo (ótimo) guiado por heurística admissível.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass

import networkx as nx

from cidade import heuristica


@dataclass
class Resultado:
    caminho: list
    tempo: float
    km: float
    expandidos: int

    @property
    def encontrado(self) -> bool:
        return len(self.caminho) > 0


def custo_caminho(G: nx.DiGraph, caminho: list) -> tuple[float, float]:
    """Soma tempo (min) e distância (km) das arestas do caminho."""
    tempo = km = 0.0
    for u, v in zip(caminho[:-1], caminho[1:]):
        tempo += G[u][v]["tempo"]
        km += G[u][v]["km"]
    return tempo, km


def _reconstruir(pais: dict, origem: int, destino: int) -> list:
    caminho = [destino]
    while caminho[-1] != origem:
        caminho.append(pais[caminho[-1]])
    return caminho[::-1]


def _resultado(G, pais, origem, destino, expandidos) -> Resultado:
    caminho = _reconstruir(pais, origem, destino)
    tempo, km = custo_caminho(G, caminho)
    return Resultado(caminho, tempo, km, expandidos)


def _sem_caminho(expandidos: int) -> Resultado:
    return Resultado([], math.inf, math.inf, expandidos)


def bfs(G: nx.DiGraph, origem: int, destino: int) -> Resultado:
    """Busca em largura: fila FIFO, expande nível por nível."""
    fila = deque([origem])
    pais = {origem: None}
    expandidos = 0
    while fila:
        no = fila.popleft()
        expandidos += 1
        if no == destino:
            return _resultado(G, pais, origem, destino, expandidos)
        for viz in sorted(G.successors(no)):
            if viz not in pais:
                pais[viz] = no
                fila.append(viz)
    return _sem_caminho(expandidos)


def dfs(G: nx.DiGraph, origem: int, destino: int) -> Resultado:
    """Busca em profundidade iterativa (pilha LIFO); vizinhos em ordem de id."""
    pilha = [(origem, None)]
    pais = {}
    visitados = set()
    expandidos = 0
    while pilha:
        no, pai = pilha.pop()
        if no in visitados:
            continue
        visitados.add(no)
        pais[no] = pai
        expandidos += 1
        if no == destino:
            return _resultado(G, pais, origem, destino, expandidos)
        for viz in sorted(G.successors(no), reverse=True):
            if viz not in visitados:
                pilha.append((viz, no))
    return _sem_caminho(expandidos)


def dijkstra(G: nx.DiGraph, origem: int, destino: int, peso: str = "tempo") -> Resultado:
    """Menor caminho por custo acumulado g(n), com fila de prioridade."""
    g = {origem: 0.0}
    pais = {origem: None}
    fechados = set()
    contador = 0  # desempate determinístico no heap
    heap = [(0.0, contador, origem)]
    expandidos = 0
    while heap:
        custo, _, no = heapq.heappop(heap)
        if no in fechados:
            continue
        fechados.add(no)
        expandidos += 1
        if no == destino:
            return _resultado(G, pais, origem, destino, expandidos)
        for viz in G.successors(no):
            novo = custo + G[no][viz][peso]
            if viz not in fechados and novo < g.get(viz, math.inf):
                g[viz] = novo
                pais[viz] = no
                contador += 1
                heapq.heappush(heap, (novo, contador, viz))
    return _sem_caminho(expandidos)


def astar(G: nx.DiGraph, origem: int, destino: int, peso: str = "tempo") -> Resultado:
    """A*: prioriza f(n) = g(n) + h(n), com h = tempo em linha reta (admissível)."""
    g = {origem: 0.0}
    pais = {origem: None}
    fechados = set()
    contador = 0
    heap = [(heuristica(G, origem, destino), contador, origem)]
    expandidos = 0
    while heap:
        _, _, no = heapq.heappop(heap)
        if no in fechados:
            continue
        fechados.add(no)
        expandidos += 1
        if no == destino:
            return _resultado(G, pais, origem, destino, expandidos)
        for viz in G.successors(no):
            novo = g[no] + G[no][viz][peso]
            if viz not in fechados and novo < g.get(viz, math.inf):
                g[viz] = novo
                pais[viz] = no
                contador += 1
                heapq.heappush(heap, (novo + heuristica(G, viz, destino), contador, viz))
    return _sem_caminho(expandidos)


ALGORITMOS_BUSCA = {"BFS": bfs, "DFS": dfs, "Dijkstra": dijkstra, "A*": astar}

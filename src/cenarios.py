"""Cenários de entrega: como dividir os pedidos entre entregadores e em que ordem visitar.

Divisão dos pedidos:
    "rr"      -> round-robin pela ordem de chegada (sem inteligência geográfica)
    "kmeans"  -> K-Means sobre as coordenadas dos pedidos (zonas de entrega)

Ordem de visita dentro de cada entregador:
    "chegada" -> ordem em que os pedidos chegaram (como é feito manualmente)
    "nn2opt"  -> vizinho mais próximo + 2-opt, sobre custos calculados com A*
    "exato"   -> Held-Karp (ótimo) quando o grupo tem até LIMITE_EXATO paradas
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from algoritmos import Resultado, astar
from cidade import Pedido
from tsp import LIMITE_EXATO, dois_opt, held_karp, vizinho_mais_proximo

SERVICO_MIN = 3.0  # tempo gasto em cada entrega (estacionar, entregar, voltar ao veículo)

CENARIOS = [
    ("Manual (baseline)", "rr", "chegada"),
    ("Rota otimizada, sem clustering", "rr", "nn2opt"),
    ("K-Means, ordem de chegada", "kmeans", "chegada"),
    ("K-Means + A* + 2-opt (proposta)", "kmeans", "nn2opt"),
    ("K-Means + ótimo exato por cluster", "kmeans", "exato"),
]
BASELINE = CENARIOS[0][0]
PROPOSTA = CENARIOS[3][0]


@dataclass
class Rota:
    entregador: int
    paradas: list        # ids dos bairros, na ordem de visita
    caminho: list        # sequência completa de nós percorridos (depósito -> ... -> depósito)
    tempo_viagem: float  # min
    km: float
    tempo_total: float   # min (viagem + tempo de serviço em cada parada)


@dataclass
class Solucao:
    nome: str
    rotas: list
    aproximada: bool = False  # True se o cenário "exato" caiu em heurística (grupo > LIMITE_EXATO)

    @property
    def tempo_total(self) -> float:
        return sum(r.tempo_total for r in self.rotas)

    @property
    def tempo_viagem(self) -> float:
        return sum(r.tempo_viagem for r in self.rotas)

    @property
    def km_total(self) -> float:
        return sum(r.km for r in self.rotas)

    @property
    def makespan(self) -> float:
        """Tempo até o ÚLTIMO entregador terminar (o que define o atraso máximo do cliente)."""
        return max((r.tempo_total for r in self.rotas), default=0.0)


class Roteador:
    """Calcula (e guarda em cache) os menores caminhos com A*."""

    def __init__(self, G):
        self.G = G
        self._cache: dict = {}

    def caminho(self, u: int, v: int) -> Resultado:
        if u == v:
            return Resultado([u], 0.0, 0.0, 0)
        if (u, v) not in self._cache:
            self._cache[(u, v)] = astar(self.G, u, v)
        return self._cache[(u, v)]

    def matriz_tempos(self, nos: list) -> dict:
        return {a: {b: self.caminho(a, b).tempo for b in nos} for a in nos}


def dividir_round_robin(pedidos: list[Pedido], k: int) -> list[list[Pedido]]:
    ordenados = sorted(pedidos, key=lambda p: p.minuto)
    return [g for g in (ordenados[i::k] for i in range(k)) if g]


def dividir_kmeans(G, pedidos: list[Pedido], k: int, seed: int = 0) -> list[list[Pedido]]:
    k = max(1, min(k, len(pedidos)))
    X = np.array([[G.nodes[p.no]["x"], G.nodes[p.no]["y"]] for p in pedidos])
    rotulos = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(X)
    grupos = [[p for p, r in zip(pedidos, rotulos) if r == c] for c in range(k)]
    return [g for g in grupos if g]


def ordenar(metodo: str, grupo: list[Pedido], roteador: Roteador, dep: int) -> tuple[list, bool]:
    """Devolve (ordem de visita em ids de bairro, aproximada?)."""
    if metodo == "chegada":
        return [p.no for p in sorted(grupo, key=lambda p: p.minuto)], False
    nos = [p.no for p in grupo]
    M = roteador.matriz_tempos([dep] + nos)
    if metodo == "exato" and len(nos) <= LIMITE_EXATO:
        return held_karp(nos, M, dep)[0], False
    ordem, _ = dois_opt(vizinho_mais_proximo(nos, M, dep), M, dep)
    return ordem, metodo == "exato"  # chegou aqui com "exato" => grupo grande, usou heurística


def construir_rota(roteador: Roteador, dep: int, ordem: list, entregador: int) -> Rota:
    caminho, tempo, km, atual = [dep], 0.0, 0.0, dep
    for no in list(ordem) + [dep]:
        if no == atual:
            continue
        r = roteador.caminho(atual, no)
        caminho += r.caminho[1:]
        tempo += r.tempo
        km += r.km
        atual = no
    return Rota(entregador, list(ordem), caminho, tempo, km, tempo + SERVICO_MIN * len(ordem))


def resolver_cenario(roteador: Roteador, dep: int, pedidos: list[Pedido], k: int,
                     nome: str, divisao: str, ordenacao: str, seed: int = 0) -> Solucao:
    if divisao == "rr":
        grupos = dividir_round_robin(pedidos, k)
    else:
        grupos = dividir_kmeans(roteador.G, pedidos, k, seed)
    rotas, aproximada = [], False
    for i, grupo in enumerate(grupos, start=1):
        ordem, aprox = ordenar(ordenacao, grupo, roteador, dep)
        aproximada = aproximada or aprox
        rotas.append(construir_rota(roteador, dep, ordem, i))
    return Solucao(nome, rotas, aproximada)


def resolver_todos(roteador: Roteador, dep: int, pedidos: list[Pedido], k: int, seed: int = 0) -> dict:
    return {nome: resolver_cenario(roteador, dep, pedidos, k, nome, div, ord_, seed)
            for nome, div, ord_ in CENARIOS}

"""Modelagem da cidade como um grafo dirigido e ponderado.

* Nós      -> bairros / locais de entrega (um deles é o depósito da Sabor Express).
* Arestas  -> ruas. Cada aresta tem distância (km) e tempo estimado (min).
* Restrições urbanas modeladas:
    - ruas de mão única (aresta existe só em um sentido);
    - ruas interditadas (obras): não entram no grafo;
    - trânsito: o tempo de viagem é multiplicado por um fator de congestionamento
      (maior na região central, no horário de pico).
"""
from __future__ import annotations

import csv
import math
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

import networkx as nx

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data"

# Velocidade máxima possível em qualquer rua (km/h). É usada pela heurística do A*.
V_MAX_KMH = 40.0

Cidade = namedtuple("Cidade", ["G", "deposito", "interditadas"])


@dataclass(frozen=True)
class Pedido:
    id: str
    no: int       # id do bairro onde o pedido deve ser entregue
    minuto: int   # horário do pedido, em minutos desde 00:00


def carregar_cidade(pasta: Path = DADOS) -> Cidade:
    """Lê data/bairros.csv e data/ruas.csv e devolve o grafo dirigido."""
    G = nx.DiGraph()
    deposito = None
    with open(Path(pasta) / "bairros.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            no = int(r["id"])
            G.add_node(no, nome=r["nome"], x=float(r["x_km"]), y=float(r["y_km"]))
            if r["tipo"] == "deposito":
                deposito = no

    interditadas = []
    with open(Path(pasta) / "ruas.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            u, v = int(r["origem"]), int(r["destino"])
            km = float(r["distancia_km"])
            vel = float(r["velocidade_kmh"])
            fator = float(r["fator_transito"])
            restricao = r["restricao"]
            if restricao == "interditada":
                interditadas.append((u, v))
                continue  # rua bloqueada: não existe no grafo
            tempo = km / vel * 60.0 * fator  # minutos
            atributos = dict(km=km, tempo=tempo, vel=vel, fator=fator, restricao=restricao)
            G.add_edge(u, v, **atributos)
            if restricao == "livre":  # mão dupla
                G.add_edge(v, u, **atributos)
    if deposito is None:
        raise ValueError("bairros.csv precisa ter um nó com tipo == 'deposito'")
    return Cidade(G, deposito, interditadas)


def distancia_euclidiana_km(G: nx.DiGraph, u: int, v: int) -> float:
    return math.hypot(G.nodes[u]["x"] - G.nodes[v]["x"], G.nodes[u]["y"] - G.nodes[v]["y"])


def heuristica(G: nx.DiGraph, no: int, destino: int) -> float:
    """Heurística do A*: tempo (min) para ir em linha reta à velocidade máxima.

    É admissível (nunca superestima) e consistente, pois toda aresta do grafo
    tem distância >= distância em linha reta e velocidade <= V_MAX_KMH, e o
    fator de trânsito é >= 1.
    """
    return distancia_euclidiana_km(G, no, destino) / V_MAX_KMH * 60.0


def carregar_pedidos(caminho: Path = DADOS / "pedidos.csv") -> list[Pedido]:
    pedidos = []
    with open(caminho, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            hh, mm = r["horario"].split(":")
            pedidos.append(Pedido(r["id_pedido"], int(r["bairro_id"]), int(hh) * 60 + int(mm)))
    return pedidos


def formatar_horario(minuto: int) -> str:
    return f"{minuto // 60:02d}:{minuto % 60:02d}"

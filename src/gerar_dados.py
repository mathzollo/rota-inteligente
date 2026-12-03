"""Gera os dados sintéticos (reprodutíveis) da cidade fictícia da Sabor Express.

Saídas em data/:
    bairros.csv  -> nós do grafo (30 bairros, 1 deles é o depósito)
    ruas.csv     -> arestas (distância, velocidade, fator de trânsito, restrição)
    pedidos.csv  -> pedidos do horário de pico (instância principal)

Uso:  python src/gerar_dados.py
"""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

import networkx as nx

from cidade import DADOS, Pedido, formatar_horario

LINHAS, COLUNAS = 5, 6
ESPACAMENTO_KM = 1.6
INDICE_DEPOSITO = 14  # linha 2, coluna 2 -> região central do mapa
SEED_CIDADE = 7
SEED_PEDIDOS_PRINCIPAL = 42
N_PEDIDOS = 18

NOMES = [
    "Centro", "Jardim Aurora", "Vila Nova", "Santa Luzia", "Boa Vista", "Alto da Serra",
    "Bela Vista", "Parque das Flores", "São José", "Cidade Jardim", "Vila Rica", "Lapa Nova",
    "Santo Antônio", "Jardim Europa", "Vila Mariana", "Praça da Matriz", "Bom Retiro",
    "Vila Esperança", "Jardim das Palmeiras", "Morro Verde", "Vila Operária",
    "Parque Industrial", "Sol Nascente", "Jardim América", "Vila Santa Rita", "Bairro do Carmo",
    "Vila Cruzeiro", "Jardim Primavera", "Vila Progresso", "Terminal Rodoviário",
]


def _construir(seed: int):
    rng = random.Random(seed)
    nomes = NOMES[:]
    nomes[0], nomes[INDICE_DEPOSITO] = nomes[INDICE_DEPOSITO], nomes[0]  # "Centro" no meio

    pos = []
    for idx in range(LINHAS * COLUNAS):
        r, c = divmod(idx, COLUNAS)
        x = c * ESPACAMENTO_KM + rng.uniform(-0.35, 0.35)
        y = r * ESPACAMENTO_KM + rng.uniform(-0.35, 0.35)
        pos.append((round(x, 3), round(y, 3)))

    pares = []
    for r in range(LINHAS):
        for c in range(COLUNAS):
            a = r * COLUNAS + c
            if c + 1 < COLUNAS:
                pares.append((a, a + 1))
            if r + 1 < LINHAS:
                pares.append((a, a + COLUNAS))
            if r + 1 < LINHAS and c + 1 < COLUNAS and rng.random() < 0.30:
                pares.append((a, a + COLUNAS + 1))
            if r + 1 < LINHAS and c > 0 and rng.random() < 0.15:
                pares.append((a, a + COLUNAS - 1))

    centro = pos[INDICE_DEPOSITO]
    ruas = []
    for a, b in pares:
        (xa, ya), (xb, yb) = pos[a], pos[b]
        euclid = math.hypot(xa - xb, ya - yb)
        dist = round(euclid * rng.uniform(1.02, 1.25), 3)  # ruas nunca são retas
        vel = rng.choice([25, 30, 40])
        meio = ((xa + xb) / 2, (ya + yb) / 2)
        if math.hypot(meio[0] - centro[0], meio[1] - centro[1]) < 3.3:
            fator = round(rng.uniform(1.3, 1.9), 2)   # centro congestionado no pico
        else:
            fator = round(rng.uniform(1.0, 1.25), 2)
        sorteio = rng.random()
        if sorteio < 0.06:
            restricao = "interditada"
        elif sorteio < 0.22:
            restricao = "mao_unica"
            if rng.random() < 0.5:
                a, b = b, a
        else:
            restricao = "livre"
        ruas.append((a + 1, b + 1, dist, vel, fator, restricao))

    bairros = [(i + 1, nomes[i], pos[i][0], pos[i][1],
                "deposito" if i == INDICE_DEPOSITO else "bairro") for i in range(LINHAS * COLUNAS)]
    return bairros, ruas


def _valido(bairros, ruas) -> bool:
    n_int = sum(1 for r in ruas if r[5] == "interditada")
    n_mao = sum(1 for r in ruas if r[5] == "mao_unica")
    if n_int < 2 or n_mao < 5:
        return False
    G = nx.DiGraph()
    G.add_nodes_from(b[0] for b in bairros)
    for u, v, _, _, _, restricao in ruas:
        if restricao == "interditada":
            continue
        G.add_edge(u, v)
        if restricao == "livre":
            G.add_edge(v, u)
    return nx.is_strongly_connected(G)  # todo bairro precisa alcançar todos os outros


def gerar_cidade(seed: int = SEED_CIDADE):
    for tentativa in range(500):
        bairros, ruas = _construir(seed + tentativa)
        if _valido(bairros, ruas):
            return bairros, ruas
    raise RuntimeError("não foi possível gerar um grafo fortemente conexo")


def gerar_pedidos(ids_candidatos, n: int, seed: int) -> list[Pedido]:
    """Sorteia n pedidos em bairros distintos, com horários no pico do almoço."""
    rng = random.Random(seed)
    nos = rng.sample(sorted(ids_candidatos), n)
    minutos = sorted(rng.randint(11 * 60 + 30, 13 * 60 + 30) for _ in range(n))
    return [Pedido(f"P{i + 1:02d}", no, m) for i, (no, m) in enumerate(zip(nos, minutos))]


def gerar_tudo(pasta: Path = DADOS) -> None:
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    bairros, ruas = gerar_cidade()

    with open(pasta / "bairros.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "nome", "x_km", "y_km", "tipo"])
        w.writerows(bairros)

    with open(pasta / "ruas.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["origem", "destino", "distancia_km", "velocidade_kmh", "fator_transito", "restricao"])
        w.writerows(ruas)

    candidatos = [b[0] for b in bairros if b[4] != "deposito"]
    pedidos = gerar_pedidos(candidatos, N_PEDIDOS, SEED_PEDIDOS_PRINCIPAL)
    with open(pasta / "pedidos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id_pedido", "bairro_id", "horario"])
        for p in pedidos:
            w.writerow([p.id, p.no, formatar_horario(p.minuto)])

    print(f"Dados gerados em {pasta}: {len(bairros)} bairros, {len(ruas)} ruas, {len(pedidos)} pedidos.")


if __name__ == "__main__":
    gerar_tudo()

"""Testes de corretude. Execute com:  python -m unittest discover -s tests -v"""
import itertools
import sys
import unittest
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from algoritmos import astar, bfs, dfs, dijkstra  # noqa: E402
from cenarios import CENARIOS, Roteador, dividir_kmeans, resolver_todos  # noqa: E402
from cidade import carregar_cidade, carregar_pedidos, heuristica  # noqa: E402
from gerar_dados import gerar_pedidos  # noqa: E402
from tsp import dois_opt, held_karp, vizinho_mais_proximo, custo_rota  # noqa: E402

CIDADE = carregar_cidade()
G = CIDADE.G
NOS = sorted(G.nodes)


def caminho_valido(caminho, origem, destino):
    return (caminho[0] == origem and caminho[-1] == destino
            and all(G.has_edge(a, b) for a, b in zip(caminho[:-1], caminho[1:])))


class TestGrafo(unittest.TestCase):
    def test_fortemente_conexo(self):
        self.assertTrue(nx.is_strongly_connected(G))

    def test_restricoes_modeladas(self):
        self.assertGreaterEqual(len(CIDADE.interditadas), 1)
        for u, v in CIDADE.interditadas:  # rua interditada não pode existir em nenhum sentido
            self.assertFalse(G.has_edge(u, v) and G.has_edge(v, u) and G[u][v]["restricao"] == "interditada")
        maos_unicas = [(u, v) for u, v in G.edges if G[u][v]["restricao"] == "mao_unica"]
        self.assertTrue(maos_unicas)
        self.assertTrue(all(not G.has_edge(v, u) for u, v in maos_unicas))

    def test_heuristica_admissivel_e_consistente(self):
        for u, v in G.edges:
            self.assertGreaterEqual(G[u][v]["tempo"] + 1e-9, heuristica(G, u, v))  # h(u) <= custo(u,v) + h(v), h(v)=0
        for u, v in G.edges:
            for destino in NOS:
                self.assertLessEqual(heuristica(G, u, destino), G[u][v]["tempo"] + heuristica(G, v, destino) + 1e-9)


class TestBusca(unittest.TestCase):
    def test_dijkstra_e_astar_sao_otimos(self):
        for u, v in itertools.permutations(NOS, 2):
            esperado = nx.dijkstra_path_length(G, u, v, weight="tempo")
            for alg in (dijkstra, astar):
                r = alg(G, u, v)
                self.assertTrue(caminho_valido(r.caminho, u, v))
                self.assertAlmostEqual(r.tempo, esperado, places=9)

    def test_bfs_minimiza_numero_de_ruas(self):
        for u, v in itertools.permutations(NOS, 2):
            r = bfs(G, u, v)
            self.assertTrue(caminho_valido(r.caminho, u, v))
            self.assertEqual(len(r.caminho) - 1, nx.shortest_path_length(G, u, v))

    def test_dfs_acha_caminho_valido(self):
        for u, v in itertools.permutations(NOS, 2):
            self.assertTrue(caminho_valido(dfs(G, u, v).caminho, u, v))

    def test_astar_expande_menos_que_dijkstra(self):
        pares = list(itertools.permutations(NOS, 2))
        exp_a = sum(astar(G, u, v).expandidos for u, v in pares)
        exp_d = sum(dijkstra(G, u, v).expandidos for u, v in pares)
        self.assertLess(exp_a, exp_d)


class TestTSP(unittest.TestCase):
    def setUp(self):
        self.roteador = Roteador(G)
        self.dep = CIDADE.deposito
        self.nos = [n for n in NOS if n != self.dep][:8]
        self.M = self.roteador.matriz_tempos([self.dep] + self.nos)

    def test_held_karp_e_otimo_por_forca_bruta(self):
        nos = self.nos[:7]
        melhor = min(custo_rota(list(p), self.M, self.dep) for p in itertools.permutations(nos))
        ordem, custo = held_karp(nos, self.M, self.dep)
        self.assertAlmostEqual(custo, melhor, places=9)
        self.assertAlmostEqual(custo_rota(ordem, self.M, self.dep), melhor, places=9)
        self.assertCountEqual(ordem, nos)

    def test_dois_opt_nunca_piora_e_nao_supera_o_otimo(self):
        nn = vizinho_mais_proximo(self.nos, self.M, self.dep)
        ordem, custo = dois_opt(nn, self.M, self.dep)
        self.assertLessEqual(custo, custo_rota(nn, self.M, self.dep) + 1e-9)
        self.assertGreaterEqual(custo + 1e-9, held_karp(self.nos, self.M, self.dep)[1])
        self.assertCountEqual(ordem, self.nos)


class TestCenarios(unittest.TestCase):
    def test_todas_as_entregas_atendidas_uma_vez(self):
        roteador = Roteador(G)
        pedidos = carregar_pedidos()
        for nome, sol in resolver_todos(roteador, CIDADE.deposito, pedidos, 3).items():
            atendidos = [n for r in sol.rotas for n in r.paradas]
            self.assertCountEqual(atendidos, [p.no for p in pedidos], nome)
            for r in sol.rotas:
                self.assertTrue(caminho_valido(r.caminho, CIDADE.deposito, CIDADE.deposito), nome)
                t = sum(G[a][b]["tempo"] for a, b in zip(r.caminho[:-1], r.caminho[1:]))
                self.assertAlmostEqual(t, r.tempo_viagem, places=9)

    def test_kmeans_particiona_os_pedidos(self):
        candidatos = [n for n in NOS if n != CIDADE.deposito]
        pedidos = gerar_pedidos(candidatos, 18, 5)
        grupos = dividir_kmeans(G, pedidos, 3)
        self.assertEqual(sorted(p.id for g in grupos for p in g), sorted(p.id for p in pedidos))

    def test_proposta_supera_baseline_em_varias_instancias(self):
        roteador = Roteador(G)
        candidatos = [n for n in NOS if n != CIDADE.deposito]
        for seed in range(200, 210):
            sols = resolver_todos(roteador, CIDADE.deposito, gerar_pedidos(candidatos, 18, seed), 3)
            self.assertLess(sols[CENARIOS[3][0]].makespan, sols[CENARIOS[0][0]].makespan)
            self.assertLessEqual(sols[CENARIOS[4][0]].tempo_viagem, sols[CENARIOS[3][0]].tempo_viagem + 1e-9)


if __name__ == "__main__":
    unittest.main()

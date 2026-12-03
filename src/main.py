"""Rota Inteligente — executa todos os experimentos e gera os resultados em outputs/ e docs/.

Uso:  python src/main.py
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import visualizacao as viz
from algoritmos import ALGORITMOS_BUSCA, astar, bfs, dfs
from cenarios import BASELINE, CENARIOS, PROPOSTA, Roteador, resolver_cenario, resolver_todos
from cidade import RAIZ, carregar_cidade, carregar_pedidos, distancia_euclidiana_km, formatar_horario
from gerar_dados import N_PEDIDOS, gerar_pedidos

SAIDA = RAIZ / "outputs"
DOCS = RAIZ / "docs"
K = 3                          # número de entregadores / clusters
SEEDS_INSTANCIAS = range(100, 130)  # 30 instâncias aleatórias de pedidos
SEED_KMEANS = 0

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def titulo(texto: str) -> None:
    print("\n" + "=" * 90 + f"\n{texto}\n" + "=" * 90)


def nome_no(G, n: int) -> str:
    return f"{G.nodes[n]['nome']} ({n})"


# ----------------------------------------------------------------------------------------------
# Experimento 1 — algoritmos de busca (todas as consultas origem -> destino)
# ----------------------------------------------------------------------------------------------
def experimento_busca(cidade) -> pd.DataFrame:
    titulo("EXPERIMENTO 1 — Algoritmos de busca de caminho (todas as 870 consultas origem→destino)")
    G = cidade.G
    pares = [(u, v) for u, v in itertools.permutations(sorted(G.nodes), 2)]
    otimo = {(u, v): astar(G, u, v).tempo for u, v in pares}
    linhas = []
    for nome, funcao in ALGORITMOS_BUSCA.items():
        tempos, kms, exp, ms, n_otimo = [], [], [], [], 0
        for u, v in pares:
            t0 = time.perf_counter()
            r = funcao(G, u, v)
            ms.append((time.perf_counter() - t0) * 1000)
            tempos.append(r.tempo)
            kms.append(r.km)
            exp.append(r.expandidos)
            n_otimo += abs(r.tempo - otimo[(u, v)]) < 1e-9
        linhas.append(dict(algoritmo=nome, tempo_medio_min=np.mean(tempos), km_medio=np.mean(kms),
                           expandidos_medio=np.mean(exp), pct_otimo=100 * n_otimo / len(pares),
                           ms_por_consulta=np.mean(ms)))
    df = pd.DataFrame(linhas)
    print(df.round(2).to_string(index=False))
    df.round(3).to_csv(SAIDA / "comparacao_busca.csv", index=False)
    viz.comparacao_busca(df, SAIDA / "comparacao_busca.png")

    # exemplo ilustrativo: do depósito ao bairro mais distante em linha reta
    origem = cidade.deposito
    destino = max((n for n in G.nodes if n != origem), key=lambda n: distancia_euclidiana_km(G, origem, n))
    res = {"BFS": bfs(G, origem, destino), "DFS": dfs(G, origem, destino), "A*": astar(G, origem, destino)}
    print(f"\nExemplo: {nome_no(G, origem)} -> {nome_no(G, destino)}")
    for nome, r in res.items():
        print(f"  {nome:4s}: {r.tempo:6.1f} min | {r.km:5.1f} km | {len(r.caminho) - 1:2d} ruas | "
              f"{r.expandidos:2d} nós expandidos | " + " -> ".join(map(str, r.caminho)))
    viz.exemplo_caminhos(cidade, res, origem, destino, SAIDA / "exemplo_caminhos.png")
    return df


# ----------------------------------------------------------------------------------------------
# Experimento 2 — instância principal (data/pedidos.csv)
# ----------------------------------------------------------------------------------------------
def experimento_principal(cidade, roteador) -> pd.DataFrame:
    titulo(f"EXPERIMENTO 2 — Instância principal (data/pedidos.csv): {N_PEDIDOS} pedidos, {K} entregadores")
    G = cidade.G
    pedidos = carregar_pedidos()
    print("Pedidos: " + ", ".join(f"{p.id}={G.nodes[p.no]['nome']}({formatar_horario(p.minuto)})" for p in pedidos))
    solucoes = resolver_todos(roteador, cidade.deposito, pedidos, K, SEED_KMEANS)

    linhas, detalhe = [], []
    for nome, sol in solucoes.items():
        linhas.append(dict(cenario=nome, makespan=sol.makespan, tempo_total=sol.tempo_total,
                           km_total=sol.km_total))
        for r in sol.rotas:
            detalhe.append(dict(cenario=nome, entregador=r.entregador, n_paradas=len(r.paradas),
                                paradas=" > ".join(map(str, r.paradas)), tempo_viagem_min=r.tempo_viagem,
                                tempo_total_min=r.tempo_total, km=r.km))
    df = pd.DataFrame(linhas)
    base = df.loc[df.cenario == BASELINE].iloc[0]
    for col in ("makespan", "tempo_total", "km_total"):
        df[f"{col}_melhora_pct"] = 100 * (base[col] - df[col]) / base[col]
    print("\n" + df.round(1).to_string(index=False))
    df.round(3).to_csv(SAIDA / "instancia_principal_resumo.csv", index=False)
    pd.DataFrame(detalhe).round(3).to_csv(SAIDA / "instancia_principal_rotas.csv", index=False)

    print("\nRotas da proposta (instância principal):")
    for r in solucoes[PROPOSTA].rotas:
        print(f"  Entregador {r.entregador}: depósito -> " + " -> ".join(nome_no(G, n) for n in r.paradas)
              + f" -> depósito | {r.tempo_total:.1f} min, {r.km:.1f} km")

    grupos = [[p for p in pedidos if p.no in r.paradas] for r in solucoes[PROPOSTA].rotas]
    viz.clusters_pedidos(cidade, grupos, SAIDA / "clusters_pedidos.png",
                         f"K-Means (k = {K}): {N_PEDIDOS} pedidos agrupados em zonas de entrega")
    viz.rotas_solucao(cidade, solucoes[BASELINE], SAIDA / "rotas_manual.png", "Baseline manual (sem IA)")
    viz.rotas_solucao(cidade, solucoes[PROPOSTA], SAIDA / "rotas_proposta.png",
                      "Proposta: K-Means + A* + vizinho mais próximo/2-opt")
    return df


# ----------------------------------------------------------------------------------------------
# Experimento 3 — 30 instâncias aleatórias
# ----------------------------------------------------------------------------------------------
def experimento_instancias(cidade, roteador) -> pd.DataFrame:
    titulo(f"EXPERIMENTO 3 — {len(SEEDS_INSTANCIAS)} instâncias aleatórias ({N_PEDIDOS} pedidos, {K} entregadores)")
    candidatos = [n for n in cidade.G.nodes if n != cidade.deposito]
    linhas = []
    for seed in SEEDS_INSTANCIAS:
        pedidos = gerar_pedidos(candidatos, N_PEDIDOS, seed)
        for nome, sol in resolver_todos(roteador, cidade.deposito, pedidos, K, SEED_KMEANS).items():
            linhas.append(dict(instancia=seed, cenario=nome, makespan=sol.makespan, tempo_total=sol.tempo_total,
                               tempo_viagem=sol.tempo_viagem, km_total=sol.km_total, aproximada=sol.aproximada))
    df = pd.DataFrame(linhas)
    df.round(3).to_csv(SAIDA / "instancias_resultados.csv", index=False)

    ordem = [c[0] for c in CENARIOS]
    base = df[df.cenario == BASELINE].set_index("instancia")
    resumo = []
    for nome in ordem:
        sub = df[df.cenario == nome].set_index("instancia")
        linha = dict(cenario=nome)
        for col in ("makespan", "tempo_total", "km_total"):
            linha[f"{col}_media"] = sub[col].mean()
            linha[f"{col}_dp"] = sub[col].std(ddof=1)
            linha[f"{col}_melhora_pct"] = (100 * (base[col] - sub[col]) / base[col]).mean()
        linha["vitorias_makespan_pct"] = 100 * (sub["makespan"] < base["makespan"] - 1e-9).mean()
        resumo.append(linha)
    resumo = pd.DataFrame(resumo)
    resumo.round(3).to_csv(SAIDA / "resumo_cenarios.csv", index=False)

    mostrar = resumo[["cenario", "makespan_media", "makespan_dp", "makespan_melhora_pct", "tempo_total_media",
                      "tempo_total_melhora_pct", "km_total_media", "km_total_melhora_pct",
                      "vitorias_makespan_pct"]]
    print(mostrar.round(1).to_string(index=False))

    # qualidade da heurística 2-opt frente ao ótimo exato (mesmos clusters)
    heur = df[df.cenario == PROPOSTA].set_index("instancia")
    exato = df[df.cenario == "K-Means + ótimo exato por cluster"].set_index("instancia")
    valido = ~exato["aproximada"]
    gap = 100 * (heur["tempo_viagem"] - exato["tempo_viagem"]) / exato["tempo_viagem"]
    print(f"\nGap do vizinho mais próximo + 2-opt vs. ótimo exato (Held-Karp), tempo de viagem: "
          f"média {gap[valido].mean():.2f}% | máx {gap[valido].max():.2f}% | "
          f"instâncias com solução ótima: {(gap[valido] < 1e-9).sum()}/{valido.sum()}")
    viz.comparacao_cenarios(resumo, SAIDA / "comparacao_cenarios.png")
    return resumo


# ----------------------------------------------------------------------------------------------
# Experimento 4 — escolha e sensibilidade de k
# ----------------------------------------------------------------------------------------------
def experimento_k(cidade, roteador) -> None:
    titulo("EXPERIMENTO 4 — Escolha de k (cotovelo, silhueta) e efeito do número de entregadores")
    G = cidade.G
    candidatos = [n for n in G.nodes if n != cidade.deposito]
    ks = list(range(1, 7))
    inercias = {k: [] for k in ks}
    silhuetas = {k: [] for k in ks if k >= 2}
    linhas = []
    for seed in SEEDS_INSTANCIAS:
        pedidos = gerar_pedidos(candidatos, N_PEDIDOS, seed)
        X = np.array([[G.nodes[p.no]["x"], G.nodes[p.no]["y"]] for p in pedidos])
        for k in ks:
            km = KMeans(n_clusters=k, n_init=20, random_state=SEED_KMEANS).fit(X)
            inercias[k].append(km.inertia_)
            if k >= 2:
                silhuetas[k].append(silhouette_score(X, km.labels_))
            sol = resolver_cenario(roteador, cidade.deposito, pedidos, k, "k", "kmeans", "nn2opt", SEED_KMEANS)
            linhas.append(dict(k=k, makespan=sol.makespan, tempo_total=sol.tempo_total, km_total=sol.km_total))
    df = pd.DataFrame(linhas)
    resumo = df.groupby("k").agg(["mean", "std"])
    resumo.columns = [f"{a}_{'media' if b == 'mean' else 'dp'}" for a, b in resumo.columns]
    resumo = resumo.reset_index()
    resumo.round(3).to_csv(SAIDA / "sensibilidade_k.csv", index=False)
    print(resumo.round(1).to_string(index=False))
    sil_media = {k: np.mean(v) for k, v in silhuetas.items()}
    print("\nSilhueta média por k: " + ", ".join(f"k={k}: {v:.3f}" for k, v in sil_media.items()))
    print("Inércia média por k:  " + ", ".join(f"k={k}: {np.mean(v):.1f}" for k, v in inercias.items()))

    viz.elbow_silhouette(ks, [np.mean(inercias[k]) for k in ks], [np.std(inercias[k], ddof=1) for k in ks],
                         list(silhuetas), [np.mean(v) for v in silhuetas.values()],
                         [np.std(v, ddof=1) for v in silhuetas.values()], K, SAIDA / "elbow_silhouette.png")
    viz.sensibilidade_k(resumo, SAIDA / "sensibilidade_k.png")


def main() -> None:
    SAIDA.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    cidade = carregar_cidade()
    G = cidade.G
    print(f"Grafo: {G.number_of_nodes()} nós, {G.number_of_edges()} arestas dirigidas, "
          f"{len(cidade.interditadas)} ruas interditadas | depósito: {nome_no(G, cidade.deposito)}")
    roteador = Roteador(G)

    viz.grafo_cidade(cidade, SAIDA / "grafo_cidade.png")
    viz.diagrama_pipeline(DOCS / "diagrama_pipeline.png")
    experimento_busca(cidade)
    experimento_principal(cidade, roteador)
    experimento_instancias(cidade, roteador)
    experimento_k(cidade, roteador)
    print(f"\nPronto! Resultados salvos em {SAIDA} e {DOCS}.")


if __name__ == "__main__":
    main()

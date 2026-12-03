"""Gráficos do projeto (matplotlib, backend sem janela -> salva PNG)."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

CORES = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
COR_BASELINE = "#9ca3af"
COR_PROPOSTA = "#2563eb"


def _pos(G) -> dict:
    return {n: (d["x"], d["y"]) for n, d in G.nodes(data=True)}


def _legenda_mapa(ax, extra=None):
    itens = [
        Line2D([0], [0], color="#9ca3af", lw=2, label="Rua de mão dupla"),
        Line2D([0], [0], color="#d97706", lw=2, marker=">", markersize=6, label="Rua de mão única"),
        Line2D([0], [0], color="#dc2626", lw=2, ls="--", label="Rua interditada (obra)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#facc15", markeredgecolor="black",
               markersize=15, label="Depósito (Sabor Express)"),
    ] + (extra or [])
    ax.legend(handles=itens, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False)


def desenhar_mapa(ax, cidade, nomes: bool = False) -> None:
    G, pos = cidade.G, _pos(cidade.G)
    feitos = set()
    for u, v in G.edges:
        if G.has_edge(v, u):
            if (v, u) in feitos:
                continue
            feitos.add((u, v))
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#9ca3af", lw=1.3, zorder=1)
        else:
            ax.annotate("", xy=pos[v], xytext=pos[u], zorder=2,
                        arrowprops=dict(arrowstyle="-|>", color="#d97706", lw=1.5, shrinkA=9, shrinkB=9))
    for u, v in cidade.interditadas:
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#dc2626", ls="--", lw=1.6, zorder=1)
    for n, (x, y) in pos.items():
        if n == cidade.deposito:
            ax.scatter(x, y, marker="*", s=520, color="#facc15", edgecolor="black", zorder=5)
        else:
            ax.scatter(x, y, s=250, color="#f3f4f6", edgecolor="#6b7280", zorder=3)
            ax.text(x, y, str(n), ha="center", va="center", fontsize=7, zorder=4)
        if nomes:
            ax.text(x, y - 0.36, G.nodes[n]["nome"], ha="center", va="top", fontsize=6, color="#374151", zorder=4)
    ax.set_aspect("equal")
    ax.margins(0.08)
    ax.axis("off")


def grafo_cidade(cidade, caminho_png) -> None:
    fig, ax = plt.subplots(figsize=(12, 8.5))
    desenhar_mapa(ax, cidade, nomes=True)
    ax.set_title("Cidade modelada como grafo dirigido (30 bairros, 58 ruas)", fontsize=13)
    _legenda_mapa(ax)
    fig.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def exemplo_caminhos(cidade, resultados: dict, origem: int, destino: int, caminho_png) -> None:
    G, pos = cidade.G, _pos(cidade.G)
    nomes = list(resultados)
    fig, axes = plt.subplots(1, len(nomes), figsize=(5.2 * len(nomes), 5.2))
    for ax, nome in zip(np.atleast_1d(axes), nomes):
        res = resultados[nome]
        desenhar_mapa(ax, cidade)
        for a, b in zip(res.caminho[:-1], res.caminho[1:]):
            ax.annotate("", xy=pos[b], xytext=pos[a], zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=2.4, shrinkA=9, shrinkB=9))
        for n, cor in ((origem, "#16a34a"), (destino, "#dc2626")):
            ax.scatter(*pos[n], s=300, color=cor, edgecolor="white", zorder=7)
            ax.text(*pos[n], str(n), ha="center", va="center", fontsize=8, color="white", weight="bold", zorder=8)
        ax.set_title(f"{nome}\n{res.tempo:.1f} min | {res.km:.1f} km | {len(res.caminho) - 1} ruas | "
                     f"{res.expandidos} nós expandidos", fontsize=9)
    fig.suptitle(f"Caminho de '{G.nodes[origem]['nome']}' (verde) até '{G.nodes[destino]['nome']}' (vermelho)",
                 fontsize=12)
    fig.savefig(caminho_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def comparacao_busca(df, caminho_png) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    cores = ["#f59e0b", "#ef4444", "#10b981", "#2563eb"]
    for ax, col, titulo, ylabel in zip(
        axes,
        ["tempo_medio_min", "expandidos_medio", "pct_otimo"],
        ["Tempo médio do caminho encontrado", "Nós expandidos por consulta (esforço)", "Caminhos ótimos encontrados"],
        ["minutos", "nós", "% das consultas"],
    ):
        barras = ax.bar(df["algoritmo"], df[col], color=cores)
        ax.bar_label(barras, fmt="%.1f", fontsize=9)
        ax.set_title(titulo, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Comparação dos algoritmos de busca (todas as 870 consultas origem→destino)", fontsize=12)
    fig.tight_layout()
    fig.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def clusters_pedidos(cidade, grupos, caminho_png, titulo: str) -> None:
    G, pos = cidade.G, _pos(cidade.G)
    fig, ax = plt.subplots(figsize=(11, 8))
    desenhar_mapa(ax, cidade)
    extra = []
    for i, grupo in enumerate(grupos):
        cor = CORES[i % len(CORES)]
        pts = np.array([pos[p.no] for p in grupo])
        for p in grupo:
            ax.scatter(*pos[p.no], s=300, color=cor, edgecolor="white", zorder=6)
            ax.text(*pos[p.no], str(p.no), ha="center", va="center", fontsize=8, color="white", weight="bold", zorder=7)
        cx, cy = pts.mean(axis=0)
        ax.scatter(cx, cy, marker="X", s=170, color=cor, edgecolor="black", zorder=8)
        extra.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=cor, markersize=11,
                            label=f"Cluster {i + 1} ({len(grupo)} pedidos)"))
    extra.append(Line2D([0], [0], marker="X", color="w", markerfacecolor="#6b7280", markeredgecolor="black",
                        markersize=10, label="Centróide"))
    ax.set_title(titulo, fontsize=12)
    _legenda_mapa(ax, extra)
    fig.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def desenhar_rotas(ax, cidade, solucao, titulo: str) -> None:
    G, pos = cidade.G, _pos(cidade.G)
    desenhar_mapa(ax, cidade)
    k = len(solucao.rotas)
    for i, rota in enumerate(solucao.rotas):
        cor = CORES[i % len(CORES)]
        desloc = (i - (k - 1) / 2) * 0.08  # separa visualmente rotas que dividem a mesma rua
        for a, b in zip(rota.caminho[:-1], rota.caminho[1:]):
            (x1, y1), (x2, y2) = pos[a], pos[b]
            L = math.hypot(x2 - x1, y2 - y1) or 1.0
            nx_, ny_ = -(y2 - y1) / L * desloc, (x2 - x1) / L * desloc
            ax.annotate("", xy=(x2 + nx_, y2 + ny_), xytext=(x1 + nx_, y1 + ny_), zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color=cor, lw=1.9, alpha=0.85, shrinkA=9, shrinkB=9,
                                        mutation_scale=9))
        for seq, no in enumerate(rota.paradas, start=1):
            x, y = pos[no]
            ax.scatter(x, y, s=300, color=cor, edgecolor="white", zorder=6)
            ax.text(x, y, str(seq), ha="center", va="center", fontsize=8, color="white", weight="bold", zorder=7)
            ax.text(x + 0.27, y + 0.27, str(no), ha="center", va="center", fontsize=6.5, color=cor, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=cor, lw=0.6))
    ax.set_title(titulo, fontsize=11)


def rotas_solucao(cidade, solucao, caminho_png, titulo: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 8.2))
    desenhar_rotas(ax, cidade, solucao, f"{titulo}\n{len(solucao.rotas)} entregadores | "
                                         f"último termina em {solucao.makespan:.0f} min | "
                                         f"tempo somado {solucao.tempo_total:.0f} min | {solucao.km_total:.1f} km")
    extra = [Line2D([0], [0], color=CORES[i % len(CORES)], lw=3,
                    label=f"Entregador {r.entregador}: {r.tempo_total:.0f} min, {r.km:.1f} km")
             for i, r in enumerate(solucao.rotas)]
    _legenda_mapa(ax, extra)
    fig.text(0.5, 0.005, "Número no círculo = ordem da entrega | número acima = id do bairro",
             ha="center", fontsize=8, color="#374151")
    fig.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def elbow_silhouette(ks_in, inercia, inercia_dp, ks_sil, silhueta, silhueta_dp, k_escolhido, caminho_png) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].errorbar(ks_in, inercia, yerr=inercia_dp, marker="o", color="#2563eb", capsize=3)
    axes[0].set_title("Método do cotovelo (inércia do K-Means)")
    axes[0].set_xlabel("k (número de clusters / entregadores)")
    axes[0].set_ylabel("soma das distâncias² aos centróides (km²)")
    axes[1].errorbar(ks_sil, silhueta, yerr=silhueta_dp, marker="o", color="#10b981", capsize=3)
    axes[1].set_title("Coeficiente de silhueta")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("silhueta média")
    for ax in axes:
        ax.axvline(k_escolhido, color="#ef4444", ls="--", lw=1, label=f"k = {k_escolhido} (adotado)")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(sorted(set(ks_in) | set(ks_sil)))
    fig.suptitle("Escolha de k — média ± desvio padrão em 30 instâncias de pedidos", fontsize=11)
    fig.tight_layout()
    fig.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def comparacao_cenarios(resumo, caminho_png) -> None:
    """resumo: DataFrame com colunas cenario, {metrica}_media, {metrica}_dp."""
    metricas = [("makespan", "Tempo até o último entregador terminar (min)"),
                ("tempo_total", "Tempo somado de todos os entregadores (min)"),
                ("km_total", "Distância total percorrida (km)")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    nomes = list(resumo["cenario"])
    cores = [COR_BASELINE, "#fbbf24", "#34d399", COR_PROPOSTA, "#1e3a8a"][: len(nomes)]
    for ax, (col, titulo) in zip(axes, metricas):
        barras = ax.bar(range(len(nomes)), resumo[f"{col}_media"], yerr=resumo[f"{col}_dp"], color=cores, capsize=4)
        ax.bar_label(barras, fmt="%.0f", padding=4, fontsize=9)
        ax.set_xticks(range(len(nomes)))
        ax.set_xticklabels([n.replace(", ", ",\n").replace(" + ", " +\n") for n in nomes],
                           fontsize=7.5, rotation=0)
        ax.set_title(titulo, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Comparação dos cenários — média ± desvio padrão em 30 instâncias aleatórias (18 pedidos, 3 entregadores)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def sensibilidade_k(df, caminho_png) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, titulo in zip(
        axes, ["makespan", "tempo_total", "km_total"],
        ["Último entregador termina (min)", "Tempo somado (min)", "Distância total (km)"],
    ):
        ax.errorbar(df["k"], df[f"{col}_media"], yerr=df[f"{col}_dp"], marker="o", color=COR_PROPOSTA, capsize=3)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("número de entregadores (k)")
        ax.set_xticks(df["k"])
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Efeito do número de entregadores — K-Means + A* + 2-opt (30 instâncias)", fontsize=12)
    fig.tight_layout()
    fig.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def diagrama_pipeline(caminho_png) -> None:
    etapas = [
        ("1. Dados", "bairros.csv\nruas.csv\npedidos.csv"),
        ("2. Grafo", "NetworkX\nDiGraph\n(mão única,\nobras, trânsito)"),
        ("3. Clustering", "K-Means\nsobre as coordenadas\ndos pedidos\n(1 cluster = 1 entregador)"),
        ("4. Menor caminho", "A* (heurística:\nlinha reta / V_max)\nentre todas as\nparadas do cluster"),
        ("5. Ordem das paradas", "Vizinho mais próximo\n+ 2-opt\n(Held-Karp p/ validar)"),
        ("6. Avaliação", "tempo, km,\nmakespan,\ncomparação com\nbaseline"),
    ]
    fig, ax = plt.subplots(figsize=(15, 3.2))
    ax.set_xlim(0, len(etapas) * 2.5)
    ax.set_ylim(0, 3)
    ax.axis("off")
    for i, (titulo, texto) in enumerate(etapas):
        x = i * 2.5 + 0.1
        ax.add_patch(FancyBboxPatch((x, 0.2), 2.0, 2.6, boxstyle="round,pad=0.05", fc="#eff6ff", ec="#2563eb", lw=1.5))
        ax.text(x + 1.0, 2.45, titulo, ha="center", va="center", fontsize=10, weight="bold", color="#1e3a8a")
        ax.text(x + 1.0, 1.3, texto, ha="center", va="center", fontsize=8.5)
        if i < len(etapas) - 1:
            ax.annotate("", xy=(x + 2.45, 1.5), xytext=(x + 2.1, 1.5),
                        arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=2))
    fig.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

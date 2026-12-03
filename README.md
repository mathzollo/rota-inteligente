# 🛵 Rota Inteligente: Otimização de Entregas com Algoritmos de IA

> Trabalho da disciplina **Artificial Intelligence Fundamentals**
> **Autor:** _<seu nome>_ · **Curso:** Engenharia da Computação · **Vídeo pitch:** _<link do YouTube>_

Solução de IA para a **Sabor Express**, uma empresa (fictícia) de delivery de comida que, nos horários de pico,
sofre com atrasos, gasto extra de combustível e clientes insatisfeitos porque os entregadores definem as rotas
apenas pela experiência. O projeto modela a cidade como um **grafo**, agrupa os pedidos com **K-Means**, calcula
os menores caminhos com **A\*** e define a ordem das paradas com **vizinho mais próximo + 2-opt**.

**Resultado principal (média de 30 instâncias aleatórias, 18 pedidos, 3 entregadores):**
em comparação com o processo manual, o último cliente é atendido **46% mais cedo**, o tempo somado dos
entregadores cai **49%** e a distância total cai **56%**.

---

## Sumário

1. [Descrição do problema e objetivos](#1-descrição-do-problema-e-objetivos)
2. [Abordagem adotada](#2-abordagem-adotada)
3. [Modelagem: a cidade como grafo](#3-modelagem-a-cidade-como-grafo)
4. [Algoritmos utilizados](#4-algoritmos-utilizados)
5. [Métricas e metodologia de avaliação](#5-métricas-e-metodologia-de-avaliação)
6. [Resultados e análise](#6-resultados-e-análise)
7. [Limitações](#7-limitações)
8. [Sugestões de melhoria](#8-sugestões-de-melhoria)
9. [Estrutura do repositório](#9-estrutura-do-repositório)
10. [Como executar](#10-como-executar)
11. [Referências](#11-referências)

---

## 1. Descrição do problema e objetivos

**Problema.** No horário de pico (almoço e jantar), a Sabor Express recebe muitos pedidos ao mesmo tempo na região
central. Hoje, cada entregador decide sozinho o caminho e a ordem das entregas. Isso gera rotas que se cruzam,
voltas desnecessárias, atrasos e maior consumo de combustível.

**Objetivo geral.** Propor uma solução baseada em IA que sugira rotas de entrega mais eficientes.

**Objetivos específicos.**

- Modelar a cidade como um grafo ponderado, com restrições urbanas (mão única, obras, trânsito).
- Encontrar o menor caminho entre pontos de entrega usando algoritmos de busca.
- Agrupar entregas próximas para dividir o trabalho entre os entregadores (clustering).
- Definir a melhor ordem de visita das paradas de cada entregador.
- Avaliar a solução com métricas objetivas e compará-la com o processo manual e com variações da própria solução.

## 2. Abordagem adotada

O problema real combina três subproblemas, e cada um é resolvido com a técnica mais adequada:

| Subproblema | Pergunta | Técnica |
|---|---|---|
| **Roteamento** | Qual o menor caminho entre dois pontos da cidade? | Busca em grafos: **A\*** (comparado com BFS, DFS e Dijkstra) |
| **Alocação** | Qual entregador atende qual pedido? | Clustering: **K-Means** sobre as coordenadas dos pedidos |
| **Sequenciamento** | Em que ordem cada entregador visita suas paradas? | Variante do Caixeiro Viajante: **vizinho mais próximo + 2-opt** (validado com solução exata **Held-Karp**) |

![Pipeline da solução](docs/diagrama_pipeline.png)

O fluxo completo, para cada conjunto de pedidos, é:

1. Carregar o grafo da cidade e os pedidos.
2. Agrupar os pedidos em *k* zonas com K-Means (um cluster por entregador).
3. Calcular, com A\*, o tempo do menor caminho entre todas as paradas de cada cluster e o depósito.
4. Ordenar as paradas de cada cluster minimizando o tempo total (vizinho mais próximo + 2-opt).
5. Montar a rota completa, passo a passo pelas ruas, e calcular tempo, distância e *makespan*.

## 3. Modelagem: a cidade como grafo

A cidade fictícia tem **30 bairros** (nós) e **58 ruas**. O grafo é **dirigido** e ponderado:

- **Nós:** bairros/pontos de entrega. O nó 15 (*Centro*) é o depósito da Sabor Express.
- **Arestas:** ruas, com distância em km, velocidade e fator de trânsito.
- **Peso usado nas buscas:** tempo estimado de viagem, em minutos:

```
tempo = (distância_km / velocidade_kmh) × 60 × fator_trânsito
```

**Restrições urbanas modeladas:**

| Restrição | Quantidade | Como entra no modelo |
|---|---|---|
| Rua de mão dupla | 47 | Duas arestas dirigidas (ida e volta) |
| Rua de **mão única** | 9 | Uma única aresta dirigida |
| Rua **interditada** (obra) | 2 | Não entra no grafo (o algoritmo precisa contornar) |
| **Trânsito** de pico | todas | Fator ≥ 1: de 1,3 a 1,9 no centro e de 1,0 a 1,25 na periferia |

O grafo resultante tem **103 arestas dirigidas** e é **fortemente conexo** (de qualquer bairro é possível chegar a
qualquer outro), propriedade verificada no código e nos testes.

![Grafo da cidade](outputs/grafo_cidade.png)

**Dados** (pasta `data/`, gerados de forma reprodutível por `src/gerar_dados.py`):

- `bairros.csv`: `id, nome, x_km, y_km, tipo`
- `ruas.csv`: `origem, destino, distancia_km, velocidade_kmh, fator_transito, restricao`
- `pedidos.csv`: `id_pedido, bairro_id, horario` (18 pedidos entre 11:30 e 13:30)

## 4. Algoritmos utilizados

Os algoritmos de busca, o 2-opt e o Held-Karp foram **implementados do zero** (`src/algoritmos.py` e `src/tsp.py`).
O K-Means usa a implementação da biblioteca scikit-learn.

### 4.1 Busca de caminho

| Algoritmo | Ideia | Ótimo em tempo? | Complexidade |
|---|---|---|---|
| **BFS** | Fila FIFO; expande por níveis. Minimiza o **número de ruas**, ignorando pesos | Não | O(V + E) |
| **DFS** | Pilha LIFO; segue um ramo até o fim. Acha *um* caminho, não o melhor | Não | O(V + E) |
| **Dijkstra** | Fila de prioridade pelo custo acumulado *g(n)*. Explora em todas as direções | **Sim** | O((V + E) log V) |
| **A\*** | Prioriza *f(n) = g(n) + h(n)*. A heurística *h* guia a busca em direção ao destino | **Sim** | O((V + E) log V) no pior caso; na prática expande menos nós |

**Heurística do A\*.** *h(n)* é o tempo para ir em linha reta até o destino à velocidade máxima (40 km/h):

```
h(n) = distância_euclidiana(n, destino) / 40 × 60
```

Ela é **admissível** (nunca superestima o custo real) e **consistente**. Isso vale porque toda rua é pelo menos tão
longa quanto a linha reta entre seus extremos, nenhuma velocidade passa de 40 km/h e o fator de trânsito é ≥ 1. Por
isso o A\* garante o caminho ótimo, como confirmam os testes automatizados (comparação com o NetworkX em todos os
870 pares origem-destino).

### 4.2 Clustering: K-Means

O K-Means (algoritmo de Lloyd) agrupa os pedidos pelas coordenadas (x, y) em *k* clusters:
inicializa *k* centróides, atribui cada pedido ao centróide mais próximo, recalcula os centróides e repete até
convergir. Complexidade O(n · k · i). Usamos `n_init=20` e semente fixa. Cada cluster vira a zona de um entregador,
o que evita rotas sobrepostas.

### 4.3 Ordem das paradas (Caixeiro Viajante)

Para cada entregador é preciso escolher a ordem de visita das paradas. Os custos entre paradas são os tempos dos
menores caminhos calculados pelo A\*. Como há mãos únicas, a matriz de custos é **assimétrica**.

- **Vizinho mais próximo:** a partir do depósito, vai sempre à parada mais próxima ainda não visitada. É rápido (O(n²)), mas míope.
- **2-opt:** melhora a rota invertendo trechos enquanto o custo diminuir.
- **Held-Karp (exato):** programação dinâmica sobre subconjuntos, O(2ⁿ·n²). Só é viável para até 12 paradas por entregador. Aqui serve para **medir quão perto do ótimo** a heurística chega.

## 5. Métricas e metodologia de avaliação

**Métricas** (tempo de serviço de 3 min por entrega, somado ao tempo de viagem):

- **Makespan:** tempo até o **último** entregador terminar. É a métrica mais ligada ao atraso máximo do cliente.
- **Tempo total:** soma do tempo de todos os entregadores (proxy de custo de mão de obra).
- **Distância total (km):** proxy de combustível e desgaste.
- **Nós expandidos, % de caminhos ótimos e tempo por consulta:** para comparar os algoritmos de busca.

**Cenários comparados** (todos com *k* = 3 entregadores):

| # | Cenário | Divisão dos pedidos | Ordem das paradas |
|---|---|---|---|
| 1 | **Manual (baseline)** | Alternada pela ordem de chegada | Ordem de chegada |
| 2 | Rota otimizada, sem clustering | Alternada pela ordem de chegada | Vizinho mais próximo + 2-opt |
| 3 | K-Means, ordem de chegada | **K-Means** | Ordem de chegada |
| 4 | **K-Means + A\* + 2-opt (proposta)** | **K-Means** | Vizinho mais próximo + 2-opt |
| 5 | K-Means + ótimo exato por cluster | **K-Means** | Held-Karp (ótimo) |

Os cenários 2 e 3 são **ablações**: mostram o efeito isolado de cada componente da proposta.
Além da instância principal (`data/pedidos.csv`), foram geradas **30 instâncias aleatórias** (sementes 100 a 129)
para que as conclusões não dependam de um sorteio específico.

## 6. Resultados e análise

> Todos os números abaixo são reproduzidos por `python src/main.py` (log completo em `outputs/log_execucao.txt`).

### 6.1 Algoritmos de busca (870 consultas origem→destino)

| Algoritmo | Tempo médio do caminho | Distância média | Nós expandidos | Caminhos ótimos | Tempo por consulta |
|---|---|---|---|---|---|
| BFS | 20,09 min | 7,02 km | 16,0 | 59,4% | 0,01 ms |
| DFS | 69,67 min | 25,73 km | 16,0 | 13,7% | 0,01 ms |
| Dijkstra | **18,88 min** | **6,82 km** | 16,0 | **100%** | 0,02 ms |
| **A\*** | **18,88 min** | **6,82 km** | **11,1** | **100%** | 0,03 ms |

![Comparação dos algoritmos de busca](outputs/comparacao_busca.png)

**Análise.**

- **Dijkstra e A\* acham sempre o caminho ótimo**, mas o A\* expande **cerca de 31% menos nós** (11,1 contra 16,0), pois a heurística o direciona ao destino.
- **BFS** acha caminhos 6% mais lentos que o ótimo: minimiza o número de ruas, não o tempo, e ignora o trânsito. Só é ótima em 59% dos casos.
- **DFS** é inadequada para roteamento: seus caminhos levam em média **3,7× mais tempo** que o ótimo, pois ela se afasta do destino e só o encontra por tentativa e erro.
- BFS, DFS e Dijkstra expandem exatamente 16,0 nós em média. Não é coincidência: a ordem de exploração dessas três não depende do destino, então o nó-alvo ocupa em média a posição (2 + 30) / 2 = 16. Só o A\* usa informação do destino.
- Em tempo de relógio, o A\* **não** foi mais rápido neste grafo minúsculo (0,03 ms contra 0,02 ms): calcular a heurística tem custo. A vantagem em nós expandidos tende a se traduzir em ganho real de tempo em grafos grandes, como o mapa de uma cidade de verdade.
- Como o A\* otimiza **tempo**, às vezes o caminho ótimo é um pouco mais longo em km que o da BFS. No exemplo abaixo, 8,5 km contra 8,3 km, mas com 1,3 min a menos.

![Exemplo de caminhos](outputs/exemplo_caminhos.png)

### 6.2 Instância principal (`data/pedidos.csv`: 18 pedidos, 3 entregadores)

| Cenário | Makespan | Tempo total | Distância | Melhora no makespan |
|---|---|---|---|---|
| Manual (baseline) | 178,2 min | 460,7 min | 139,2 km | n/a |
| Rota otimizada, sem clustering | 126,1 min | 320,5 min | 90,3 km | 29,2% |
| K-Means, ordem de chegada | 132,1 min | 362,8 min | 108,4 km | 25,8% |
| **K-Means + A\* + 2-opt (proposta)** | **80,6 min** | **228,7 min** | **61,4 km** | **54,7%** |
| K-Means + ótimo exato por cluster | 78,1 min | 215,3 min | 57,0 km | 56,1% |

| Clusters do K-Means (k = 3) | Rotas do baseline manual | Rotas da proposta |
|---|---|---|
| ![Clusters](outputs/clusters_pedidos.png) | ![Manual](outputs/rotas_manual.png) | ![Proposta](outputs/rotas_proposta.png) |

Nas rotas do baseline, os três entregadores cruzam a cidade inteira e passam várias vezes pelas mesmas ruas. Na
proposta, cada um atende uma zona compacta e as rotas quase não se sobrepõem. Os três terminam em tempos parecidos
(74, 81 e 74 min).

### 6.3 Trinta instâncias aleatórias (média ± desvio padrão)

| Cenário | Makespan (min) | Melhora vs. manual | Tempo total (min) | Melhora | Distância (km) | Melhora | Vitórias no makespan |
|---|---|---|---|---|---|---|---|
| Manual (baseline) | 161,8 ± 16,1 | n/a | 422,9 | n/a | 131,1 | n/a | n/a |
| Rota otimizada, sem clustering | 111,4 ± 7,2 | 30,6% | 303,2 | 28,0% | 90,0 | 30,9% | 100% |
| K-Means, ordem de chegada | 131,9 ± 22,9 | 17,8% | 306,3 | 27,1% | 89,7 | 31,0% | 86,7% |
| **K-Means + A\* + 2-opt (proposta)** | **86,5 ± 11,3** | **46,2%** | **214,2** | **49,0%** | **57,7** | **55,6%** | **100%** |
| K-Means + ótimo exato por cluster | 82,9 ± 9,7 | 48,3% | 208,9 | 50,3% | 55,7 | 57,1% | 100% |

*"Melhora" é a média das melhoras percentuais por instância (comparação pareada). "Vitórias" é a fração das 30 instâncias em que o cenário termina antes do baseline.*

![Comparação dos cenários](outputs/comparacao_cenarios.png)

**Análise.**

- **A proposta vence o baseline em 100% das instâncias**, com ganho médio de 46% no makespan, 49% no tempo total e 56% na distância.
- **Os componentes se complementam.** Só otimizar a ordem (cenário 2) dá −31% no makespan, e só agrupar com K-Means (cenário 3) dá −18%. Juntos (cenário 4), chegam a −46%. A comparação 2 → 4 isola o valor do clustering: com a ordem já otimizada, o K-Means reduz o makespan em mais 22% (111,4 → 86,5 min) e o tempo total em 29%.
- **O clustering sozinho é instável** (desvio padrão de 22,9 min no makespan, contra 7,2 do cenário 2). O K-Means minimiza a distância aos centróides, mas **não equilibra a carga**: às vezes um entregador recebe um cluster bem maior que os outros e define o makespan. Isso explica por que o cenário 3 perde em makespan para o cenário 2, mesmo percorrendo a mesma distância total (89,7 contra 90,0 km).
- **Qualidade da heurística.** O vizinho mais próximo + 2-opt ficou, em média, **3,4% acima do ótimo exato** (Held-Karp) em tempo de viagem, com pior caso de 14,5%, e achou a solução ótima em 11 das 30 instâncias. Para uma heurística que roda em milissegundos, é um resultado muito bom.
- **O A\* é essencial no pipeline.** Ele calcula as matrizes de custo entre paradas respeitando mãos únicas, obras e trânsito. Uma rota feita só com distância em linha reta seria inviável na prática.

### 6.4 Escolha e efeito do número de entregadores (*k*)

![Cotovelo e silhueta](outputs/elbow_silhouette.png)

| k | Makespan (min) | Tempo total (min) | Distância (km) | Silhueta média |
|---|---|---|---|---|
| 1 | 187,9 | 187,9 | 49,6 | n/a |
| 2 | 108,0 | 196,2 | 51,8 | 0,397 |
| **3** | **86,5** | **214,2** | **57,7** | **0,409** |
| 4 | 67,7 | 229,9 | 62,3 | 0,415 |
| 5 | 62,8 | 257,3 | 71,4 | 0,395 |
| 6 | 58,2 | 283,1 | 79,8 | 0,368 |

![Sensibilidade a k](outputs/sensibilidade_k.png)

- **Há um trade-off claro:** mais entregadores diminuem o makespan (cada cliente espera menos), mas aumentam o tempo total e a distância, porque cada um faz sua própria ida e volta ao depósito.
- O **cotovelo** da inércia é suave (não há um ponto de quebra nítido) e a **silhueta** é praticamente igual para *k* = 2, 3 e 4 (0,40 a 0,42), com máximo em *k* = 4 por margem mínima. Ou seja, os dados não indicam um *k* "natural" muito forte.
- Adotamos ***k* = 3** como cenário-base (a frota assumida da Sabor Express) e porque ele fica no platô da silhueta com um bom equilíbrio entre espera e custo. A escolha final de *k* é, na prática, uma decisão de negócio: quanto vale reduzir a espera frente ao custo de mais um entregador. O gráfico acima fornece os números para essa decisão.

## 7. Limitações

- **Dados sintéticos.** A cidade, as velocidades e o trânsito foram simulados (de forma reprodutível). Os valores absolutos não representam uma cidade real, e o que se pode afirmar são as diferenças relativas entre os métodos.
- **Baseline simplificado.** O "manual" é um modelo: divisão alternada pela ordem de chegada e visita nessa mesma ordem. Entregadores experientes provavelmente fazem melhor que isso, então o ganho real tende a ser menor que os percentuais da tabela, embora a ordem dos cenários deva se manter.
- **K-Means não equilibra a carga** e usa distância euclidiana, não o tempo real do grafo (ruas de mão única podem fazer dois pontos "próximos" ficarem distantes na prática).
- **Sem capacidade nem janelas de tempo.** Não modelamos limite de pedidos por entregador, prazos por cliente nem prioridade de pedidos.
- **Trânsito estático.** O fator de trânsito é fixo por rua, sem variar ao longo do dia.
- **Heurística de sequenciamento.** O 2-opt não garante o ótimo (média de 3,4% acima, pior caso de 14,5%), e o Held-Karp exato só escala até cerca de 12 paradas por entregador.
- **Atribuição única:** um pedido por bairro e um conjunto de pedidos conhecido de antemão (modo estático, sem pedidos chegando durante as rotas).

## 8. Sugestões de melhoria

- **Balancear os clusters** (K-Means com restrição de tamanho ou *capacitated clustering*) para reduzir ainda mais o makespan e a variância.
- **Clusterizar pelo tempo de viagem do grafo**, em vez da distância euclidiana (por exemplo, k-medoids sobre a matriz de tempos).
- **Resolver o problema completo como VRP** (*Vehicle Routing Problem*) com janelas de tempo e capacidade, usando MILP ou OR-Tools, e usar a solução da proposta como ponto de partida.
- **Metaheurísticas** (Or-opt, busca tabu, algoritmos genéticos) para fechar o gap de 3,4% do 2-opt.
- **Trânsito em tempo real e dinâmico**, atualizando os pesos das arestas a partir de dados de GPS, como no sistema ORION da UPS, e **replanejamento** quando entram novos pedidos.
- **Dados reais:** importar o grafo viário de verdade (OpenStreetMap, via OSMnx) e comparar com pedidos históricos.
- **Aprendizado de máquina:** prever o tempo de viagem por trecho e horário, alimentando os pesos do grafo.

## 9. Estrutura do repositório

```
rota-inteligente/
├── README.md                  # este documento
├── requirements.txt           # dependências Python
├── data/                      # dados de entrada (CSV)
│   ├── bairros.csv            #   nós do grafo
│   ├── ruas.csv               #   arestas do grafo
│   └── pedidos.csv            #   pedidos da instância principal
├── src/
│   ├── gerar_dados.py         # gera os CSVs (reprodutível)
│   ├── cidade.py              # grafo, restrições e heurística
│   ├── algoritmos.py          # BFS, DFS, Dijkstra e A* (do zero)
│   ├── tsp.py                 # vizinho mais próximo, 2-opt e Held-Karp
│   ├── cenarios.py            # K-Means, divisão dos pedidos e métricas
│   ├── visualizacao.py        # gráficos
│   └── main.py                # executa todos os experimentos
├── tests/test_projeto.py      # 12 testes automatizados
├── docs/diagrama_pipeline.png # diagrama do modelo
└── outputs/                   # gráficos (PNG), tabelas (CSV) e log da execução
```

## 10. Como executar

Requer **Python 3.10+**.

```bash
# 1) clonar o repositório e entrar na pasta
git clone <url-do-seu-repositorio>
cd rota-inteligente

# 2) (opcional) criar um ambiente virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3) instalar as dependências
pip install -r requirements.txt

# 4) rodar todos os experimentos (gera gráficos e tabelas em outputs/)
python src/main.py

# 5) (opcional) regenerar os dados de entrada
python src/gerar_dados.py

# 6) rodar os testes automatizados
python -m unittest discover -s tests -v
```

A execução completa leva poucos segundos. Os resultados são **determinísticos** (sementes fixas): rodar de novo
produz exatamente os mesmos números deste README.

**Saídas geradas em `outputs/`:** `grafo_cidade.png`, `exemplo_caminhos.png`, `comparacao_busca.png`,
`clusters_pedidos.png`, `rotas_manual.png`, `rotas_proposta.png`, `comparacao_cenarios.png`, `elbow_silhouette.png`,
`sensibilidade_k.png`, as tabelas `*.csv` e o `log_execucao.txt`.

## 11. Referências

- Hart, P. E.; Nilsson, N. J.; Raphael, B. *A Formal Basis for the Heuristic Determination of Minimum Cost Paths* (A\*). IEEE Transactions on Systems Science and Cybernetics, 1968.
- Dijkstra, E. W. *A note on two problems in connexion with graphs*. Numerische Mathematik, 1959.
- Lloyd, S. P. *Least squares quantization in PCM* (K-Means). IEEE Transactions on Information Theory, 1982.
- Held, M.; Karp, R. M. *A dynamic programming approach to sequencing problems*. SIAM Journal, 1962.
- Croes, G. A. *A method for solving traveling-salesman problems* (2-opt). Operations Research, 1958.
- Russell, S.; Norvig, P. *Artificial Intelligence: A Modern Approach*. Pearson (capítulos de busca em grafos).
- Material de apoio indicado no enunciado do trabalho: sistema **ORION** da UPS (heurísticas e dados de trânsito em tempo real), estudo sobre K-Means, DBSCAN e MILP para logística, artigo sobre otimização de rotas com IA e o case da Kardinal.ai sobre entrega de produtos frescos.
- Bibliotecas: [NetworkX](https://networkx.org), [scikit-learn](https://scikit-learn.org), [Matplotlib](https://matplotlib.org), [pandas](https://pandas.pydata.org).

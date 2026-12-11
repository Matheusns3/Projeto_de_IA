"""
REDE DE AGUA DE SIQUEIRA CAMPOS — SIMULADOR COM AGENTE

ONDE ESTA CADA COISA
PARTE 1: ajustes (cores, pressao, tamanhos de estouro, horarios).
PARTE 2: a rede, a pressao e o estouro de cano.
PARTE 3: o agente (perceber, prever, localizar, isolar, re-rotear, caminhao).
PARTE 4: o desenho, a animacao, os cliques e as teclas.
PARTE 5: os dados do mapa (as listas compridas ficam no fim).
PARTE 6: inicio do programa.

COMO USAR A TELA
Clique direito numa esquina ........ estoura o cano ali (voce escolhe onde)
E e depois clique numa esquina ..... tambem estoura o cano ali
1, 2, 3 ............................ tamanho do estouro (pequeno, medio, grande)
H .................................. muda o horario (muda o consumo de agua)
M .................................. agente automatico ou manual
A .................................. no modo manual, o agente da o proximo passo
Clique esquerdo numa valvula ....... abre ou fecha a valvula na mao
R .................................. reinicia tudo
F11 ou F / Esc ..................... liga ou desliga a tela cheia

Os scripts gerar_dados.py, treinar_modelo.py e avaliar_agente.py usam a
rede e o agente deste arquivo (eles fazem "import" daqui).
"""

import bisect
import heapq
import math
import os
import textwrap
import time

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

plt.rcParams["toolbar"] = "none"

# O matplotlib ja usa H, R e F como atalhos proprios; aqui eles ficam livres
plt.rcParams["keymap.home"] = []
plt.rcParams["keymap.fullscreen"] = []

# PARTE 1 (AJUSTES)

corFundo = "#07131f"          # fundo da janela
corRua = "#162c40"            # ruas fora da rota
corCano = "#1b5e82"           # cano com agua
corCanoBrilho = "#3aa6d8"     # brilho do cano com agua
corCanoSeco = "#5d2a33"       # cano sem agua
corFluxo = "#9ff3ff"          # gotinhas de agua
corAberta = "#00e676"         # valvula aberta e abastecida
corFechada = "#ff1744"        # valvula fechada
corSeca = "#68798a"           # valvula sem agua
corVazamento = "#ff9100"      # vazamento ativo
corOk = "#4ade80"             # vazamento isolado / esquina atendida
corReservatorio = "#29b6f6"   # anel do reservatorio
corRisco = "#e040fb"          # esquina que o modelo previu que vai ficar sem agua
corCaminhao = "#ffd54f"       # rota e caminhao-pipa
corTexto = "#cfe3f2"          # textos da tela
corCaminhoNovo = "#00e676"    # caminho novo da agua depois do re-roteamento

velocidadeFluxo = 0.16        # velocidade das gotinhas
intervaloQuadro = 45          # milissegundos entre quadros
espacoMinimoValvulas = 0.22   # distancia minima entre duas valvulas
raioClique = 0.15             # distancia maxima do clique ate a esquina
velocidadeRelogio = 1.0       # minutos simulados por segundo depois do estouro
pausaAgente = 3.5             # segundos entre um passo e outro do agente (automatico)
velocidadeCaminhao = 0.9      # unidades do mapa por segundo
capacidadeCaminhao = 15       # esquinas que o caminhao-pipa atende por viagem

# Numero da esquina do reservatorio na lista NOS (PARTE 5)
# NOS[190] = (3.47, 5.78) -> esquina do reservatorio
RESERVATORIO = 190

# Semente dos dados simulados: com ela, densidade e historico de falhas de
# cada esquina saem sempre iguais (na tela, no treino e na avaliacao)
SEMENTE = 42

# Pressao em metros de coluna d'agua (mca)
pressaoReservatorio = 40.0    # pressao na saida do reservatorio
pressaoMinima = 10.0          # abaixo disso a esquina fica sem agua (NBR 12218)
coefPerda = 1.68              # perda de pressao por comprimento em operacao normal
expoentePerda = 1.85          # expoente da formula de Hazen-Williams
vazaoMinimaCano = 20.0        # menor cano da rede aguenta o consumo de 20 esquinas
perdaLocalEstouro = 0.8       # mca perdidos no rombo por unidade de vazao que escapa

# Tamanho do estouro = vazao que escapa pelo cano, medida em "consumos de
# esquina" (30 = a agua que 30 esquinas gastam ao mesmo tempo)
TAMANHOS = {
    "1": ("pequeno", 10.0),
    "2": ("medio", 25.0),
    "3": ("grande", 45.0),
}
vazaoEstouroDados = (5.0, 50.0)   # faixa de tamanhos sorteada no gerar_dados.py
tempoAbertura = 6.0           # minutos ate o estouro chegar perto da vazao total

# Sensores de pressao
ruidoSensor = 0.3             # erro de cada leitura (mca)
chanceFalhaSensor = 0.02      # chance de uma leitura vir vazia (sensor falhou)
minutosLeitura = 3            # o agente decide olhando os 3 primeiros minutos
minutoFinal = 30              # "vai faltar" = sem agua aos 30 minutos

# Consumo relativo por hora do dia (1.0 = consumo medio)
CONSUMO_HORA = [
    0.55, 0.50, 0.50, 0.50, 0.55, 0.70, 0.95, 1.20, 1.15, 1.00, 0.95, 1.00,
    1.05, 1.00, 0.95, 0.95, 1.00, 1.10, 1.25, 1.30, 1.20, 1.00, 0.80, 0.65,
]
HORARIOS = [3, 7, 14, 19]     # horarios que a tecla H percorre

PASTA = os.path.dirname(os.path.abspath(__file__))
ARQUIVO_MODELO = os.path.join(PASTA, "modelo_falta_agua.joblib")


# PARTE 2 (A REDE, A PRESSAO E O ESTOURO)

def montarGrafo():
    # Transforma as esquinas e os canos em um grafo do NetworkX
    grafo = nx.Graph()

    # Cada esquina eh um no com sua posicao
    for indice, (x, y) in enumerate(NOS):
        grafo.add_node(indice, x=x, y=y)

    # Cada cano eh uma aresta, o peso eh o comprimento do trecho, entao o
    # Dijkstra vai preferir os caminhos mais curtos
    for a, b in CANOS:
        grafo.add_edge(a, b, comprimento=math.dist(NOS[a], NOS[b]))

    return grafo


class Rede:
    """
    Guarda o estado da rede: valvulas fechadas, estouro, horario e a arvore
    de abastecimento (de qual esquina cada esquina recebe agua).
    """

    def __init__(self):
        self.grafo = montarGrafo()

        # Dados simulados de cada esquina (Synthetic Data, com NumPy)
        rng = np.random.default_rng(SEMENTE)
        self.densidade = rng.uniform(0.6, 1.4, len(NOS))   # consumo relativo
        self.densidade[RESERVATORIO] = 0.0
        desgaste = rng.uniform(0.2, 2.0, len(NOS))
        self.falhas = rng.poisson(desgaste)                  # historico de falhas

        # Cada cano eh dimensionado para a vazao que ele leva no dia a dia
        self.fechadas = set()
        self.calcularRotas()
        self.vazaoProjeto = self.calcularVazaoProjeto()

        self.hora = 14
        self.reiniciar()

    def calcularVazaoProjeto(self):
        """
        Vazao de projeto de cada cano: o consumo medio de todas as esquinas
        que dependem dele. Canos de tronco (perto do reservatorio) ficam
        grossos e canos de ponta ficam finos. Os canos que fecham os ciclos
        da malha nao levam agua no dia a dia e ficam com o tamanho minimo.
        """
        vazao = {n: self.densidade[n] for n in self.grafo}
        for no in reversed(self.ordem):
            vazao[self.pai[no]] += vazao[no]

        projeto = {}
        for a, b in self.grafo.edges:
            projeto[(min(a, b), max(a, b))] = vazaoMinimaCano
        for no, p in self.pai.items():
            chave = (min(p, no), max(p, no))
            projeto[chave] = max(vazaoMinimaCano, vazao[no])
        return projeto

    def reiniciar(self):
        # Volta ao normal: tudo aberto, sem estouro
        self.fechadas = set()
        self.estouro = None
        self.vazaoEstouro = 0.0
        self.tempoAbertura = tempoAbertura
        self.minuto = 0.0
        self.leituras = None
        self.calcularRotas()
        self.recalcular()

    def calcularRotas(self):
        """
        Dijkstra a partir do reservatorio, sem passar por esquinas com valvula
        fechada. Cada esquina escolhe um "pai" (a esquina de onde vem a agua)
        e a malha, que tem ciclos, vira uma arvore de abastecimento.
        """
        abertas = [n for n in self.grafo if n not in self.fechadas or n == RESERVATORIO]
        malha = self.grafo.subgraph(abertas)

        pred, self.distancia = nx.dijkstra_predecessor_and_distance(
            malha, RESERVATORIO, weight="comprimento"
        )

        self.pai = {}
        for no, candidatos in pred.items():
            if no != RESERVATORIO:
                self.pai[no] = min(candidatos, key=lambda p: (self.distancia[p], p))

        # Filhos de cada esquina (quem recebe agua dela)
        self.filhos = {n: [] for n in self.grafo}
        for no, p in self.pai.items():
            self.filhos[p].append(no)

        # Ordem do reservatorio para as pontas: o pai sempre vem antes do filho
        self.profundidade = {RESERVATORIO: 0}
        fila = [RESERVATORIO]
        i = 0
        while i < len(fila):
            atual = fila[i]
            i += 1
            for filho in self.filhos[atual]:
                self.profundidade[filho] = self.profundidade[atual] + 1
                fila.append(filho)
        self.ordem = fila[1:]

        # Quantas esquinas dependem de cada esquina (tamanho da sub-arvore)
        self.dependentes = {n: 0 for n in self.grafo}
        for no in reversed(self.ordem):
            self.dependentes[self.pai[no]] += self.dependentes[no] + 1

    def dependentesDe(self, no):
        # Todas as esquinas que recebem agua passando por "no"
        resultado = set()
        pilha = list(self.filhos.get(no, []))
        while pilha:
            atual = pilha.pop()
            resultado.add(atual)
            pilha.extend(self.filhos[atual])
        return resultado

    def vazaoNoMinuto(self, minuto):
        # O estouro abre aos poucos ate chegar na vazao total
        if self.estouro is None:
            return 0.0
        return self.vazaoEstouro * (1.0 - math.exp(-minuto / self.tempoAbertura))

    def calcularPressao(self, minuto):
        """
        Pressao de cada esquina = pressao do reservatorio menos as perdas no
        caminho ate ela. A vazao em cada cano eh o consumo de todas as
        esquinas que dependem dele, e a perda cresce com
        (vazao / vazao de projeto) ^ 1.85. Quando passa mais agua do que o
        cano foi feito para levar, a pressao despenca. Por isso um estouro
        derruba a pressao no ponto do estouro e em TODOS os dependentes dele,
        e um re-roteamento pode deixar a pressao baixa no caminho novo.
        """
        consumo = CONSUMO_HORA[self.hora]

        # Consumo de cada esquina ligada, mais a agua que escapa no estouro
        vazao = np.zeros(len(NOS))
        for no in self.ordem:
            if no in self.ligados:
                vazao[no] = self.densidade[no] * consumo
        if self.estouro in self.ligados:
            vazao[self.estouro] += self.vazaoNoMinuto(minuto)

        # Soma das pontas para o reservatorio: cada cano carrega a agua de
        # todos os seus dependentes
        for no in reversed(self.ordem):
            if no in self.ligados and self.pai[no] != RESERVATORIO:
                vazao[self.pai[no]] += vazao[no]

        # Pressao do reservatorio para as pontas
        pressao = np.zeros(len(NOS))
        pressao[RESERVATORIO] = pressaoReservatorio
        for no in self.ordem:
            if no in self.ligados:
                p = self.pai[no]
                comprimento = self.grafo[p][no]["comprimento"]
                projeto = self.vazaoProjeto[(min(p, no), max(p, no))]
                perda = coefPerda * comprimento * (vazao[no] / projeto) ** expoentePerda

                # No ponto do estouro a agua sai pelo rombo e a pressao cai
                # mais ainda; os dependentes recebem agua dali, entao caem junto
                if no == self.estouro:
                    perda += perdaLocalEstouro * self.vazaoNoMinuto(minuto)

                pressao[no] = max(0.0, pressao[p] - perda)
        return pressao

    def recalcular(self):
        # Uma esquina esta ligada se o pai esta ligado e a valvula dela esta aberta
        self.ligados = {RESERVATORIO}
        for no in self.ordem:
            if self.pai[no] in self.ligados and no not in self.fechadas:
                self.ligados.add(no)

        # Ligada nao basta: com pressao abaixo do minimo a agua nao chega
        self.pressao = self.calcularPressao(self.minuto)
        self.comAgua = {n for n in self.ligados if self.pressao[n] >= pressaoMinima}
        self.semAgua = set(self.grafo) - self.comAgua

        # O vazamento esta ativo enquanto a agua chega no ponto do estouro
        self.vazamentoAtivo = self.estouro is not None and self.estouro in self.ligados

    def estourar(self, no, vazao, abertura=tempoAbertura):
        # Novo estouro: a rede volta ao normal e o cano estoura em "no"
        self.reiniciar()
        self.estouro = no
        self.vazaoEstouro = vazao
        self.tempoAbertura = abertura
        self.recalcular()

    def lerSensores(self, rng):
        # Leituras dos minutos 0 a 3, com erro e algumas falhas (NaN)
        leituras = {}
        for minuto in range(minutosLeitura + 1):
            valor = self.calcularPressao(minuto) + rng.normal(0, ruidoSensor, len(NOS))
            valor[rng.random(len(NOS)) < chanceFalhaSensor] = np.nan
            leituras[minuto] = valor
        self.leituras = leituras
        return leituras

    def avancar(self, minutos):
        # Passa o tempo depois do estouro
        self.minuto = min(minutoFinal, self.minuto + minutos)
        self.recalcular()

    def alternar(self, no):
        # Abre ou fecha a valvula de uma esquina (clique na tela)
        if no == RESERVATORIO:
            return False
        if no in self.fechadas:
            self.fechadas.remove(no)
        else:
            self.fechadas.add(no)
        self.recalcular()
        return True

    def isolar(self, no):
        # Fecha a valvula: a agua para de chegar ali e nos dependentes
        self.fechadas.add(no)
        self.recalcular()

    def rerotear(self):
        # Recalcula o Dijkstra sem as esquinas fechadas: os dependentes que
        # tiverem outro caminho voltam a receber agua por ele
        self.calcularRotas()
        self.recalcular()


# Colunas que o modelo usa (uma linha por esquina)
FEATURES = [
    "pressao_normal",     # leitura antes do estouro (minuto 0)
    "pressao_min1",       # leitura no minuto 1
    "pressao_min2",       # leitura no minuto 2
    "pressao_min3",       # leitura no minuto 3
    "queda",              # quanto caiu do minuto 0 ao 3
    "queda_pct",          # a mesma queda em porcentagem
    "velocidade_queda",   # mca por minuto entre o minuto 1 e o 3
    "queda_pai",          # queda da esquina de onde vem a agua
    "queda_vizinhos",     # queda media das esquinas vizinhas
    "profundidade",       # quantas esquinas ate o reservatorio
    "dependentes",        # quantas esquinas dependem desta
    "dist_reservatorio",  # distancia pela rede ate o reservatorio
    "consumo_horario",    # consumo esperado no horario
    "densidade",          # consumo relativo da esquina (simulado)
    "falhas_anteriores",  # historico de falhas da esquina (simulado)
]


def montarTabela(rede, leituras):
    """
    Monta a tabela (DataFrame do Pandas) com o que o agente sabe nos
    primeiros minutos: uma linha por esquina, colunas = FEATURES.
    Leituras vazias (NaN) ficam vazias: o modelo trata isso na imputacao.
    """
    p0, p1, p2, p3 = (leituras[m] for m in range(minutosLeitura + 1))
    queda = p0 - p3

    esquinas = [n for n in range(len(NOS)) if n != RESERVATORIO]
    linhas = []
    for n in esquinas:
        vizinhos = [queda[v] for v in rede.grafo[n] if not np.isnan(queda[v])]
        pai = rede.pai.get(n)
        linhas.append({
            "pressao_normal": p0[n],
            "pressao_min1": p1[n],
            "pressao_min2": p2[n],
            "pressao_min3": p3[n],
            "queda": queda[n],
            "queda_pct": queda[n] / p0[n] if p0[n] > 0 else np.nan,
            "velocidade_queda": (p1[n] - p3[n]) / 2.0,
            "queda_pai": queda[pai] if pai is not None else np.nan,
            "queda_vizinhos": float(np.mean(vizinhos)) if vizinhos else np.nan,
            "profundidade": rede.profundidade.get(n, np.nan),
            "dependentes": rede.dependentes.get(n, 0),
            "dist_reservatorio": rede.distancia.get(n, np.nan),
            "consumo_horario": CONSUMO_HORA[rede.hora],
            "densidade": rede.densidade[n],
            "falhas_anteriores": rede.falhas[n],
        })
    return pd.DataFrame(linhas, index=pd.Index(esquinas, name="esquina"))


# PARTE 3 (O AGENTE)

def esquinas(n):
    # "1 esquina", "5 esquinas"
    return "1 esquina" if n == 1 else f"{n} esquinas"


def buscar(grafo, origem, destino, usarHeuristica=True):
    """
    Busca de menor caminho pelas ruas.
    Com heuristica eh o A* (usa a distancia em linha reta ate o destino);
    sem heuristica eh o Dijkstra. Devolve o caminho, o custo e quantas
    esquinas foram expandidas, para comparar as duas buscas.
    """
    def h(n):
        return math.dist(NOS[n], NOS[destino]) if usarHeuristica else 0.0

    fila = [(h(origem), 0.0, origem)]
    custo = {origem: 0.0}
    veioDe = {}
    expandidas = set()

    while fila:
        _, g, atual = heapq.heappop(fila)
        if atual in expandidas:
            continue
        expandidas.add(atual)
        if atual == destino:
            break
        for vizinho in grafo[atual]:
            novo = g + grafo[atual][vizinho]["comprimento"]
            if novo < custo.get(vizinho, math.inf):
                custo[vizinho] = novo
                veioDe[vizinho] = atual
                heapq.heappush(fila, (novo + h(vizinho), novo, vizinho))

    caminho = [destino]
    while caminho[-1] != origem:
        caminho.append(veioDe[caminho[-1]])
    caminho.reverse()
    return caminho, custo[destino], len(expandidas)


def planejarRota(grafo, base, destinos, limite=capacidadeCaminhao):
    """
    Rota do caminhao-pipa: sai da base, vai sempre para a esquina sem agua
    mais proxima (em linha reta) e usa o A* para achar o caminho pelas ruas.
    Esquinas sem agua que estao no caminho tambem sao atendidas. Para quando
    atende "limite" esquinas (a agua de uma viagem acaba).
    """
    rota = [base]
    faltam = set(destinos)
    atendidas = []
    atual = base
    expandidasA = 0
    expandidasD = 0

    while faltam and len(atendidas) < limite:
        proximo = min(faltam, key=lambda n: (math.dist(NOS[atual], NOS[n]), n))
        caminho, _, nA = buscar(grafo, atual, proximo, usarHeuristica=True)
        _, _, nD = buscar(grafo, atual, proximo, usarHeuristica=False)
        expandidasA += nA
        expandidasD += nD

        for no in caminho[1:]:
            rota.append(no)
            if no in faltam:
                faltam.discard(no)
                atendidas.append(no)
                if len(atendidas) == limite:
                    break
        atual = rota[-1]

    # Distancia percorrida ate chegar em cada esquina (para a animacao)
    percorrido = [0.0]
    for a, b in zip(rota, rota[1:]):
        percorrido.append(percorrido[-1] + grafo[a][b]["comprimento"])
    chegada = {}
    for no, d in zip(rota, percorrido):
        if no in atendidas and no not in chegada:
            chegada[no] = d

    return {
        "faltaram": len(faltam),
        "rota": rota,
        "percorrido": percorrido,
        "chegada": chegada,
        "comprimento": percorrido[-1],
        "expandidasA": expandidasA,
        "expandidasDijkstra": expandidasD,
    }


class Agente:
    """
    Agente da rede de agua.
    Sensores: pressao em cada esquina. Atuadores: valvulas e caminhao-pipa.
    A cada tecla A ele executa um passo:
    1. Perceber e prever: le as pressoes e o modelo diz quem vai ficar sem agua
    2. Localizar e isolar: acha o estouro e fecha a valvula dele
    3. Re-rotear: Dijkstra procura outro caminho para os dependentes
    4. Caminhao-pipa: rota com A* para quem continuou sem agua
    """

    def __init__(self, rede):
        self.rede = rede
        self.modelo = None
        self.limiar = 0.5
        self.limiarRegra = 0.15
        self.nomeModelo = "regra simples (sem modelo treinado)"
        try:
            import joblib
            pacote = joblib.load(ARQUIVO_MODELO)
            self.modelo = pacote["modelo"]
            self.limiar = pacote["limiar"]
            self.limiarRegra = pacote.get("limiarRegra", self.limiarRegra)
            self.nomeModelo = pacote.get("nome", "modelo treinado")
        except Exception:
            pass
        self.reiniciar()

    def reiniciar(self):
        self.passo = 0
        self.probabilidade = None
        self.risco = set()
        self.realFalta = set()
        self.suspeito = None
        self.tentativas = 0
        self.cortados = set()
        self.recuperados = set()
        self.caminhoNovo = []
        self.plano = None
        self.registro = []

    def prever(self, tabela):
        # Probabilidade de cada esquina ficar sem agua
        if self.modelo is not None:
            prob = self.modelo.predict_proba(tabela[FEATURES])[:, 1]
            return pd.Series(prob, index=tabela.index), self.limiar
        # Sem modelo: a regra simples vira 0 ou 1
        regra = (tabela["queda_pct"] >= self.limiarRegra).astype(float)
        return regra, 0.5

    def suspeitosDeEstouro(self, leituras, quantos=3):
        """
        O estouro fica onde a queda de pressao "salta": a esquina que caiu
        muito mais do que a esquina de onde vem a agua dela (o pai).
        Os dependentes caem junto com o estouro, entao o salto deles eh
        quase zero; o salto grande fica no ponto do estouro.
        Devolve as esquinas com os maiores saltos, do maior para o menor.
        """
        queda = leituras[0] - leituras[minutosLeitura]
        saltos = []
        for n in self.rede.ordem:
            p = self.rede.pai[n]
            if np.isnan(queda[n]) or np.isnan(queda[p]):
                continue
            saltos.append((queda[n] - queda[p], n))
        saltos.sort(reverse=True)
        return [n for _, n in saltos[:quantos]]

    def executarProximoPasso(self):
        rede = self.rede
        if rede.estouro is None or rede.leituras is None:
            return "Nenhum estouro ainda. Clique com o botao direito numa esquina."
        if self.passo == 0 and rede.minuto < minutosLeitura:
            return f"Aguardando {minutosLeitura} minutos de leituras dos sensores..."

        if self.passo == 0:
            texto = self.passoPrever()
        elif self.passo == 1:
            texto = self.passoIsolar()
        elif self.passo == 2:
            texto = self.passoRerotear()
        elif self.passo == 3:
            texto = self.passoCaminhao()
        else:
            return "O agente terminou. R reinicia, ou estoure outro cano."

        self.passo += 1
        self.registro.append(texto)
        return texto

    def passoPrever(self):
        rede = self.rede
        tabela = montarTabela(rede, rede.leituras)
        self.probabilidade, limiar = self.prever(tabela)
        self.risco = set(self.probabilidade.index[self.probabilidade >= limiar])

        # O que aconteceria sem o agente (so para comparar)
        final = rede.calcularPressao(minutoFinal)
        self.realFalta = {n for n in tabela.index if final[n] < pressaoMinima}
        acertos = len(self.risco & self.realFalta)
        return (f"1. Previsao: {esquinas(len(self.risco))} em risco "
                f"(sem agente seriam {len(self.realFalta)}; acertou {acertos})")

    def passoIsolar(self):
        """
        Fecha a valvula do suspeito numero 1. O medidor de vazao na saida do
        reservatorio mostra se a agua continua escapando; se continuar, o
        agente reabre e tenta o proximo suspeito (ate 3 tentativas).
        """
        rede = self.rede
        suspeitos = self.suspeitosDeEstouro(rede.leituras)
        tentativas = 0
        contido = False
        for suspeito in suspeitos:
            tentativas += 1
            rede.isolar(suspeito)
            if not rede.vazamentoAtivo:
                contido = True
                break
            rede.fechadas.discard(suspeito)   # nao era ali: reabre
            rede.recalcular()

        # Se nenhuma tentativa deu certo, fica fechado o suspeito mais forte
        if not contido:
            suspeito = suspeitos[0]
            rede.isolar(suspeito)
        self.suspeito = suspeito
        self.tentativas = tentativas

        # Quem ficou sem agua por causa da valvula fechada
        self.cortados = rede.dependentesDe(self.suspeito)
        situacao = "contido" if not rede.vazamentoAtivo else "NAO contido"
        return (f"2. Fechou a valvula da esquina {self.suspeito} "
                f"(estouro real: {rede.estouro}, {tentativas} tentativa(s)): "
                f"vazamento {situacao}, {len(self.cortados)} dependentes cortados")

    def passoRerotear(self):
        rede = self.rede
        rede.rerotear()
        self.recuperados = self.cortados & rede.comAgua

        # Caminho novo: de onde a agua entra na area cortada ate cada
        # dependente recuperado (para desenhar em verde na tela)
        trechos = set()
        for no in self.recuperados:
            atual = no
            while atual in self.cortados:
                pai = rede.pai[atual]
                trechos.add((pai, atual))
                atual = pai
        self.caminhoNovo = sorted(trechos)
        return (f"3. Re-roteou com Dijkstra: {len(self.recuperados)} de "
                f"{len(self.cortados)} dependentes voltaram a ter agua")

    def passoCaminhao(self):
        rede = self.rede
        destinos = sorted(rede.semAgua - {RESERVATORIO})
        if not destinos:
            self.plano = None
            return "4. Ninguem ficou sem agua: o caminhao-pipa nao precisa sair"
        self.plano = planejarRota(rede.grafo, RESERVATORIO, destinos)
        a = self.plano["expandidasA"]
        d = self.plano["expandidasDijkstra"]
        atende = len(self.plano["chegada"])
        texto = f"4. Caminhao-pipa atende {atende} de {esquinas(len(destinos))} sem agua"
        if self.plano["faltaram"]:
            texto += f" (capacidade de {capacidadeCaminhao} por viagem)"
        return (texto + f", rota de {self.plano['comprimento']:.1f}; "
                f"A* expandiu {a} esquinas, Dijkstra {d}")


# PARTE 4 (A TELA)
# O mapa, as gotinhas, a pressao, o agente e o caminhao-pipa

AJUDA = (
    "Clique direito numa esquina: estoura o cano ali\n"
    "E + clique: tambem estoura (sem botao direito)\n"
    "1 2 3: tamanho do estouro     H: horario\n"
    "M: agente automatico/manual   A: proximo passo\n"
    "Clique numa valvula: abre/fecha   R: reinicia\n"
    "F11 ou F: tela cheia"
)

# Cores da pressao: vermelho (sem agua) -> laranja -> amarelo -> azul (cheia)
mapaPressao = LinearSegmentedColormap.from_list(
    "pressao",
    [(0.0, "#ff1744"), (0.25, "#ff9100"), (0.5, "#ffe066"), (1.0, "#4dd0e1")],
)
normaPressao = Normalize(0, pressaoReservatorio)


def posicaoNaRota(plano, distancia):
    # Ponto (x, y) a uma certa distancia do inicio da rota do caminhao
    percorrido = plano["percorrido"]
    rota = plano["rota"]
    if distancia >= percorrido[-1]:
        return NOS[rota[-1]]
    i = bisect.bisect_right(percorrido, distancia) - 1
    a, b = NOS[rota[i]], NOS[rota[i + 1]]
    trecho = percorrido[i + 1] - percorrido[i]
    u = 0.0 if trecho == 0 else (distancia - percorrido[i]) / trecho
    return (a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]))


class Tela:
    def __init__(self, rede, agente):
        self.rede = rede
        self.agente = agente
        self.rng = np.random.default_rng()    # ruido dos sensores muda a cada estouro
        self.t0 = time.perf_counter()         # instante zero da animacao
        self.ultimoQuadro = self.t0
        self.inicioCaminhao = None
        self.listaDestinos = []
        self.atendidas = 0
        self.dependentesEstouro = set()
        self.tamanho = "2"
        self.modoEstouro = False
        self.automatico = True                # o agente age sozinho
        self.proximaAcao = None               # quando o agente da o proximo passo
        self.explicacao = ""
        self.mensagem = "Clique com o botao direito numa esquina para estourar um cano."

        # A figura ocupa a tela inteira
        self.fig = plt.figure(figsize=(12, 10), dpi=100, facecolor=corFundo)
        try:
            self.fig.canvas.manager.set_window_title("Rede de Agua — Siqueira Campos")
        except Exception:
            pass

        # Um unico eixo para o mapa; o espaco no alto fica para a faixa do agente
        self.eixo = self.fig.add_axes([0.01, 0.01, 0.98, 0.98])
        self.eixo.set_facecolor(corFundo)
        self.eixo.set_aspect("equal")
        self.eixo.axis("off")
        self.eixo.set_xlim(-0.2, 7.0)
        self.eixo.set_ylim(-0.3, 17.2)

        self.escolherValvulas()
        self.montarMapa()
        self.montarPaineis()
        self.reconstruirCanos()
        self.atualizarVisual()

        # Eventos de mouse e teclado
        self.fig.canvas.mpl_connect("button_press_event", self.aoClicar)
        self.fig.canvas.mpl_connect("key_press_event", self.aoTeclar)

        self.timer = None
        self.telaCheia = False
        self.definirTelaCheia(True)

    def definirTelaCheia(self, ligada):
        # Liga/desliga a tela cheia (funciona no Mac e no Windows)
        if ligada == self.telaCheia:
            return
        try:
            self.fig.canvas.manager.full_screen_toggle()
            self.telaCheia = ligada
        except Exception:
            pass

    def escolherValvulas(self):
        """
        Escolhe valvulas com espacamento minimo entre elas.
        Sem esse filtro, muitas esquinas vizinhas viram bolinhas quase uma
        em cima da outra; os cruzamentos (esquinas com mais canos) tem
        prioridade.
        """
        grau = {i: 0 for i in range(len(NOS))}
        for a, b in CANOS:
            grau[a] += 1
            grau[b] += 1

        ordem = sorted(range(len(NOS)), key=lambda i: (-grau[i], i))

        escolhidas = []
        for i in ordem:
            if i == RESERVATORIO:
                continue
            if math.dist(NOS[i], NOS[RESERVATORIO]) < espacoMinimoValvulas:
                continue
            if all(math.dist(NOS[i], NOS[j]) >= espacoMinimoValvulas for j in escolhidas):
                escolhidas.append(i)

        self.valvulasIdx = escolhidas
        self.conjuntoValvulas = set(escolhidas)

    def montarMapa(self):
        eixo = self.eixo

        # Todas as ruas, apagadas, por baixo de tudo
        eixo.add_collection(LineCollection(
            [[NOS[a], NOS[b]] for a, b in CANOS],
            colors=corRua, linewidths=0.9, zorder=1,
        ))

        # Canos da rota em duas camadas (os trechos mudam no re-roteamento)
        self.canosBase = LineCollection([], linewidths=3.4, capstyle="round", zorder=2)
        self.canosBrilho = LineCollection(
            [], linewidths=1.3, capstyle="round", zorder=3, alpha=0.95
        )
        eixo.add_collection(self.canosBase)
        eixo.add_collection(self.canosBrilho)

        # Caminho novo da agua depois do re-roteamento (verde)
        self.canosNovos = LineCollection(
            [], colors=corCaminhoNovo, linewidths=3.0, capstyle="round",
            alpha=0.9, zorder=3.6,
        )
        eixo.add_collection(self.canosNovos)

        # Contorno do bairro
        eixo.plot(
            [p[0] for p in CONTORNO], [p[1] for p in CONTORNO],
            color="#ffe066", linewidth=1.4, linestyle=":", alpha=0.55, zorder=4,
        )

        # Gotinhas (a posicao eh calculada em animar)
        self.pontosBrilho = eixo.scatter(
            [], [], s=46, color=corFluxo, alpha=0.12, linewidths=0, zorder=5
        )
        self.pontos = eixo.scatter([], [], s=9, color=corFluxo, linewidths=0, zorder=5.5)

        # Pressao de cada esquina: pontinhos coloridos
        self.esquinas = [n for n in range(len(NOS)) if n != RESERVATORIO]
        self.pontosPressao = eixo.scatter(
            [NOS[n][0] for n in self.esquinas], [NOS[n][1] for n in self.esquinas],
            s=10, linewidths=0, zorder=4.6,
        )

        # Valvulas clicaveis, com contorno branco para destacar
        self.valvulas = eixo.scatter(
            [NOS[i][0] for i in self.valvulasIdx], [NOS[i][1] for i in self.valvulasIdx],
            s=42, edgecolors="white", linewidths=0.6, zorder=6,
        )

        # Valvulas fechadas fora das valvulas desenhadas
        self.fechadasExtras = eixo.scatter(
            [], [], s=46, marker="s", color=corFechada,
            edgecolors="white", linewidths=0.6, zorder=6.5,
        )

        # Aneis nas esquinas que o modelo previu que vao ficar sem agua
        self.aneisRisco = eixo.scatter(
            [], [], s=150, facecolors="none", edgecolors=corRisco,
            linewidths=1.3, zorder=6.2,
        )

        # Reservatorio: anel azul (nao pode ser fechado nem estourar)
        eixo.add_patch(Circle(
            NOS[RESERVATORIO], 0.20, facecolor="none",
            edgecolor=corReservatorio, linewidth=2.4, zorder=7,
        ))

        # Estouro: anel tracejado, laranja quando vazando e verde quando isolado
        self.anelVazamento = Circle(
            (0, 0), 0.22, facecolor="none", edgecolor=corVazamento,
            linewidth=2.2, linestyle="--", zorder=7, visible=False,
        )
        eixo.add_patch(self.anelVazamento)

        # Valvula que o agente fechou: um X grande
        self.valvulaAgente = eixo.scatter(
            [], [], s=220, marker="X", color=corFechada,
            edgecolors="white", linewidths=1.0, zorder=8.5,
        )

        # Etiquetas com seta, para mostrar onde o agente agiu
        estiloEtiqueta = dict(
            fontsize=10, fontweight="bold", zorder=9, visible=False,
            arrowprops=dict(arrowstyle="->", color="white", linewidth=1.2),
            bbox=dict(boxstyle="round,pad=0.3", facecolor=corFundo, linewidth=1.2),
        )
        self.rotuloEstouro = eixo.annotate("", xy=(0, 0), xytext=(0, 0), **estiloEtiqueta)
        self.rotuloValvula = eixo.annotate("", xy=(0, 0), xytext=(0, 0), **estiloEtiqueta)

        # Caminhao-pipa: rota, esquinas a atender e o proprio caminhao
        (self.linhaRota,) = eixo.plot(
            [], [], color=corCaminhao, linewidth=2.0, linestyle=(0, (4, 3)),
            alpha=0.9, zorder=7.5,
        )
        self.destinos = eixo.scatter(
            [], [], s=70, marker="D", facecolors="none",
            edgecolors=corCaminhao, linewidths=1.3, zorder=7.6,
        )
        self.caminhao = eixo.scatter(
            [], [], s=130, marker="s", color=corCaminhao,
            edgecolors="black", linewidths=0.8, zorder=8,
        )

    def montarPaineis(self):
        # Faixa do agente (alto), status (esquerda), ajuda (rodape),
        # escala e legenda (direita)
        self.faixa = self.fig.text(
            0.5, 0.985, "", color="white", fontsize=12, ha="center", va="top",
            linespacing=1.35, zorder=20,
            bbox=dict(boxstyle="round,pad=0.7", facecolor="#0d2236", linewidth=2.2),
        )
        self.textoPainel = self.fig.text(
            0.015, 0.97, "", color=corTexto, fontsize=9.5,
            family="monospace", va="top", ha="left",
        )
        self.fig.text(
            0.015, 0.02, AJUDA, color="#7f9bb3", fontsize=8.5,
            family="monospace", va="bottom", ha="left",
        )

        eixoBarra = self.fig.add_axes([0.93, 0.52, 0.012, 0.3])
        barra = self.fig.colorbar(
            ScalarMappable(norm=normaPressao, cmap=mapaPressao), cax=eixoBarra
        )
        barra.set_label("Pressao (mca)", color=corTexto)
        barra.ax.tick_params(colors=corTexto, labelsize=8)
        barra.outline.set_edgecolor(corRua)
        eixoBarra.axhline(pressaoMinima, color="white", linewidth=1.2)
        eixoBarra.text(
            -0.6, pressaoMinima, "minimo ", color="white", fontsize=7,
            ha="right", va="center", transform=eixoBarra.get_yaxis_transform(),
        )

        itens = [
            Line2D([], [], marker="o", ls="none", color=corAberta, mec="white", label="valvula aberta"),
            Line2D([], [], marker="o", ls="none", color=corSeca, mec="white", label="valvula sem agua"),
            Line2D([], [], color=corCanoSeco, linewidth=3, label="cano sem agua"),
            Line2D([], [], marker="o", ls="none", mfc="none", mec=corVazamento, mew=2, label="cano estourado"),
            Line2D([], [], marker="o", ls="none", mfc="none", mec=corRisco, mew=1.5, label="1. previsto sem agua"),
            Line2D([], [], marker="X", ls="none", color=corFechada, mec="white", ms=9, label="2. valvula fechada pelo agente"),
            Line2D([], [], color=corCaminhoNovo, linewidth=3, label="3. caminho novo da agua"),
            Line2D([], [], marker="s", ls="none", color=corCaminhao, mec="black", label="4. caminhao-pipa"),
        ]
        self.fig.legend(
            handles=itens, loc="lower right", bbox_to_anchor=(0.99, 0.03),
            frameon=False, fontsize=8.5, labelcolor=corTexto,
        )

    def reconstruirCanos(self):
        # Refaz os canos e as gotinhas quando a arvore de abastecimento muda
        self.arestas = [(p, no) for no, p in self.rede.pai.items()]
        segmentos = [[NOS[p], NOS[no]] for p, no in self.arestas]
        self.canosBase.set_segments(segmentos)
        self.canosBrilho.set_segments(segmentos)
        self.prepararGotinhas()

    def prepararGotinhas(self):
        # Calcula os dados fixos das duas gotinhas de cada trecho
        px0 = np.array([NOS[p][0] for p, _ in self.arestas])
        py0 = np.array([NOS[p][1] for p, _ in self.arestas])
        px1 = np.array([NOS[n][0] for _, n in self.arestas])
        py1 = np.array([NOS[n][1] for _, n in self.arestas])

        # Trechos curtos demais teriam gotinhas piscando rapido, usa um minimo
        comprimento = np.maximum(np.hypot(px1 - px0, py1 - py0), 0.06)

        # Duplica tudo: cada trecho tem duas gotinhas
        self.px0 = np.concatenate([px0, px0])
        self.py0 = np.concatenate([py0, py0])
        self.px1 = np.concatenate([px1, px1])
        self.py1 = np.concatenate([py1, py1])
        self.comprimento = np.concatenate([comprimento, comprimento])

        # Fases diferentes para as gotinhas nao ficarem alinhadas
        self.fases = np.concatenate([
            np.full(len(px0), 0.12),
            np.full(len(px0), 0.62),
        ])

    def animar(self, agora):
        # Move as gotinhas pela rota
        passo = (agora - self.t0) * velocidadeFluxo / self.comprimento
        u = (self.fases + passo) % 1.0

        xs = self.px0 + u * (self.px1 - self.px0)
        ys = self.py0 + u * (self.py1 - self.py0)

        # Onde nao chega agua, a gotinha some (NaN)
        xs = np.where(self.ativos, xs, np.nan)
        ys = np.where(self.ativos, ys, np.nan)

        posicoes = np.column_stack([xs, ys])
        self.pontos.set_offsets(posicoes)
        self.pontosBrilho.set_offsets(posicoes)

        # Aneis da previsao e anel do estouro pulsam para chamar atencao
        pulso = 0.5 + 0.5 * math.sin((agora - self.t0) * 5.0)
        self.aneisRisco.set_sizes([120 + 90 * pulso])
        if self.rede.vazamentoAtivo:
            self.anelVazamento.set_radius(0.20 + 0.08 * pulso)

        # Move o caminhao-pipa e marca as esquinas ja atendidas
        plano = self.agente.plano
        if plano is not None and self.inicioCaminhao is not None:
            andou = (agora - self.inicioCaminhao) * velocidadeCaminhao
            self.caminhao.set_offsets([posicaoNaRota(plano, andou)])
            self.atendidas = sum(1 for n in self.listaDestinos if plano["chegada"][n] <= andou)
            self.destinos.set_edgecolors([
                corOk if plano["chegada"][n] <= andou else corCaminhao
                for n in self.listaDestinos
            ])

    def posicionarEtiqueta(self, etiqueta, no, texto, cor):
        # Coloca a etiqueta ao lado da esquina, para o lado com mais espaco
        x, y = NOS[no]
        dx = -1.6 if x > 3.5 else 1.6
        etiqueta.set_text(texto)
        etiqueta.xy = (x, y)
        etiqueta.set_position((x + dx, y + 0.5))
        etiqueta.set_color(cor)
        etiqueta.get_bbox_patch().set_edgecolor(cor)
        etiqueta.set_visible(True)

    def atualizarVisual(self):
        # Repinta canos, gotinhas, pressao, valvulas, estouro e agente
        rede = self.rede
        agente = self.agente

        # Canos: molhado (azul, com o brilho na cor da pressao) ou seco (vinho)
        molhados = np.array([filho in rede.comAgua for _, filho in self.arestas])
        coresPressao = mapaPressao(normaPressao(rede.pressao[[f for _, f in self.arestas]]))
        self.canosBase.set_colors([corCano if m else corCanoSeco for m in molhados])
        self.canosBrilho.set_colors([
            coresPressao[i] if m else corCanoSeco for i, m in enumerate(molhados)
        ])
        self.ativos = np.concatenate([molhados, molhados])

        # Pressao de cada esquina
        self.pontosPressao.set_facecolors(mapaPressao(normaPressao(rede.pressao[self.esquinas])))

        # Valvulas: vermelha (fechada), verde (com agua) ou cinza (sem agua)
        cores = []
        for i in self.valvulasIdx:
            if i in rede.fechadas:
                cores.append(corFechada)
            elif i in rede.comAgua:
                cores.append(corAberta)
            else:
                cores.append(corSeca)
        self.valvulas.set_facecolors(cores)

        extras = [n for n in rede.fechadas if n not in self.conjuntoValvulas]
        self.fechadasExtras.set_offsets(np.array([NOS[n] for n in extras]).reshape(-1, 2))

        # Estouro: anel e etiqueta
        if rede.estouro is None:
            self.anelVazamento.set_visible(False)
            self.rotuloEstouro.set_visible(False)
        else:
            self.anelVazamento.set_center(NOS[rede.estouro])
            self.anelVazamento.set_visible(True)
            if rede.vazamentoAtivo:
                self.anelVazamento.set_edgecolor(corVazamento)
                self.posicionarEtiqueta(
                    self.rotuloEstouro, rede.estouro, "cano estourado", corVazamento
                )
            else:
                self.anelVazamento.set_edgecolor(corOk)
                self.anelVazamento.set_radius(0.22)
                self.rotuloEstouro.set_visible(False)

        # 1. Previsao do modelo (some depois do re-roteamento)
        risco = sorted(agente.risco) if agente.passo <= 2 else []
        self.aneisRisco.set_offsets(np.array([NOS[n] for n in risco]).reshape(-1, 2))

        # 2. Valvula fechada pelo agente
        if agente.suspeito is not None and agente.suspeito in rede.fechadas:
            self.valvulaAgente.set_offsets([NOS[agente.suspeito]])
            self.posicionarEtiqueta(
                self.rotuloValvula, agente.suspeito,
                "o agente fechou\nesta valvula", corFechada,
            )
        else:
            self.valvulaAgente.set_offsets(np.empty((0, 2)))
            self.rotuloValvula.set_visible(False)

        # 3. Caminho novo da agua
        self.canosNovos.set_segments([[NOS[a], NOS[b]] for a, b in agente.caminhoNovo])

        # 4. Rota do caminhao
        plano = agente.plano
        if plano is None:
            self.linhaRota.set_data([], [])
            self.destinos.set_offsets(np.empty((0, 2)))
            self.caminhao.set_offsets(np.empty((0, 2)))
        else:
            self.linhaRota.set_data(
                [NOS[n][0] for n in plano["rota"]], [NOS[n][1] for n in plano["rota"]]
            )

        self.atualizarPainel()
        self.atualizarFaixa()

    def atualizarFaixa(self):
        # Faixa no alto: o que esta acontecendo e o que o agente fez
        rede = self.rede
        agente = self.agente

        if rede.estouro is None:
            titulo = "REDE NORMAL"
            texto = "Clique com o botao direito numa esquina para estourar um cano"
            cor = corReservatorio
        elif agente.passo == 0:
            titulo = f"CANO ESTOURADO NA ESQUINA {rede.estouro}"
            if rede.minuto < minutosLeitura:
                texto = (f"A pressao esta caindo ali e nos {len(self.dependentesEstouro)} "
                         f"dependentes. O agente esta lendo os sensores: minuto "
                         f"{int(rede.minuto)} de {minutosLeitura}")
            elif self.automatico:
                texto = "Sensores lidos. O agente vai agir agora."
            else:
                texto = "Sensores lidos. Aperte A para o agente agir (modo manual)."
            cor = corVazamento
        elif agente.passo == 1:
            titulo = "AGENTE  1 de 4:  PREVER"
            texto = self.explicacao
            cor = corRisco
        elif agente.passo == 2:
            titulo = "AGENTE  2 de 4:  ISOLAR O ESTOURO"
            texto = self.explicacao
            cor = corFechada
        elif agente.passo == 3:
            titulo = "AGENTE  3 de 4:  RE-ROTEAR A AGUA"
            texto = self.explicacao
            cor = corCaminhoNovo
        else:
            terminou = agente.plano is None or self.atendidas == len(self.listaDestinos)
            semAguaAgora = len(rede.semAgua - {RESERVATORIO}) - self.atendidas
            if terminou:
                titulo = "AGENTE TERMINOU"
                texto = (f"Sem o agente: {esquinas(len(agente.realFalta))} sem agua em "
                         f"{minutoFinal} min.  Com o agente: {semAguaAgora}.")
                cor = corOk
            else:
                titulo = "AGENTE  4 de 4:  CAMINHAO-PIPA"
                texto = (f"{self.explicacao}  Atendidas: {self.atendidas} de "
                         f"{len(self.listaDestinos)}")
                cor = corCaminhao

        linhas = [titulo] + textwrap.wrap(texto, 90)
        self.faixa.set_text("\n".join(linhas))
        self.faixa.get_bbox_patch().set_edgecolor(cor)

    def atualizarPainel(self):
        rede = self.rede
        agente = self.agente
        nome, _ = TAMANHOS[self.tamanho]

        linhas = [
            "REDE DE AGUA - SIQUEIRA CAMPOS",
            "",
            f"Horario: {rede.hora}h (consumo {CONSUMO_HORA[rede.hora]:.2f}x)",
            f"Proximo estouro: {nome}",
            f"Agente: {'automatico' if self.automatico else 'manual (tecla A)'}",
            f"Previsao: {agente.nomeModelo}",
            "",
        ]
        if self.modoEstouro:
            linhas.insert(4, ">> MODO ESTOURO: clique numa esquina")

        if rede.estouro is None:
            linhas.append("Nenhum cano estourado")
        else:
            linhas.append(f"Estouro na esquina {rede.estouro} | minuto {rede.minuto:4.1f}")
            linhas.append(f"Vazamento: {'ATIVO' if rede.vazamentoAtivo else 'contido'}")
            linhas.append(f"Dependentes do estouro: {len(self.dependentesEstouro)}")

        ligadas = [rede.pressao[n] for n in rede.ligados if n != RESERVATORIO]
        menor = min(ligadas) if ligadas else 0.0
        linhas.append(f"Esquinas sem agua: {len(rede.semAgua - {RESERVATORIO})}")
        linhas.append(f"Menor pressao: {menor:.1f} mca")

        linhas += ["", "O QUE O AGENTE FEZ"]
        if not agente.registro:
            linhas.append("   nada ainda")
        for texto in agente.registro:
            linhas += textwrap.wrap(texto, 46, subsequent_indent="   ")
        if agente.plano is not None and self.inicioCaminhao is not None:
            linhas.append(f"   atendidas: {self.atendidas} de {len(self.listaDestinos)}")

        linhas.append("")
        linhas += textwrap.wrap("> " + self.mensagem, 46)
        self.textoPainel.set_text("\n".join(linhas))

    def esquinaMaisProxima(self, x, y, candidatas):
        # Esquina mais perto do clique, dentro do raio de clique
        melhor = None
        menorDistancia = raioClique ** 2
        for i in candidatas:
            distancia = (NOS[i][0] - x) ** 2 + (NOS[i][1] - y) ** 2
            if distancia < menorDistancia:
                menorDistancia = distancia
                melhor = i
        return melhor

    def estourarEm(self, no):
        # Estoura o cano na esquina escolhida, com o tamanho escolhido
        nome, vazao = TAMANHOS[self.tamanho]
        self.rede.estourar(no, vazao)
        self.rede.lerSensores(self.rng)
        self.agente.reiniciar()
        self.inicioCaminhao = None
        self.proximaAcao = None
        self.modoEstouro = False
        self.dependentesEstouro = self.rede.dependentesDe(no)
        self.reconstruirCanos()
        self.mensagem = (
            f"Cano {nome} estourou na esquina {no}: "
            f"{len(self.dependentesEstouro)} esquinas dependem dela."
        )

    def executarPassoAgente(self):
        # O agente da um passo e a tela explica o que ele fez
        agente = self.agente
        passoAntes = agente.passo
        texto = agente.executarProximoPasso()
        if agente.passo == passoAntes:
            self.mensagem = texto            # nao andou: mostra o aviso
            return

        if passoAntes == 0:
            self.explicacao = (
                f"O modelo leu as pressoes e previu que {esquinas(len(agente.risco))} "
                f"vao ficar sem agua (aneis roxos). Muitas ainda tem agua agora."
            )
        elif passoAntes == 1:
            situacao = ("o vazamento parou" if not self.rede.vazamentoAtivo
                        else "mas o vazamento continua")
            self.explicacao = (
                f"Achou o estouro na esquina {agente.suspeito} pela queda de pressao "
                f"e fechou a valvula (X vermelho): {situacao}. Os "
                f"{len(agente.cortados)} dependentes ficaram cortados."
            )
        elif passoAntes == 2:
            self.reconstruirCanos()
            faltam = len(agente.cortados) - len(agente.recuperados)
            self.explicacao = (
                f"O Dijkstra achou um caminho novo (verde) e {len(agente.recuperados)} "
                f"de {len(agente.cortados)} dependentes voltaram a ter agua."
            )
            if faltam:
                self.explicacao += f" {faltam} ficaram sem pressao suficiente."
        elif passoAntes == 3:
            if agente.plano is None:
                self.explicacao = "Ninguem ficou sem agua: o caminhao nao precisa sair."
            else:
                self.listaDestinos = sorted(agente.plano["chegada"])
                self.destinos.set_offsets(
                    np.array([NOS[n] for n in self.listaDestinos]).reshape(-1, 2)
                )
                self.atendidas = 0
                self.inicioCaminhao = time.perf_counter()
                self.explicacao = (
                    f"Levando agua para {esquinas(len(self.listaDestinos))} pela rota "
                    f"do A* (amarela)."
                )

        self.mensagem = ("Agente terminou. Estoure outro cano ou aperte R."
                         if agente.passo >= 4 else self.explicacao)
        self.atualizarVisual()

    def aoClicar(self, evento):
        if evento.inaxes is not self.eixo or evento.xdata is None:
            return

        # Botao direito (ou E + clique): estoura o cano na esquina clicada
        # (no Mac, alguns sistemas mandam o botao direito como botao 2)
        if evento.button in (2, 3) or (evento.button == 1 and self.modoEstouro):
            no = self.esquinaMaisProxima(evento.xdata, evento.ydata, range(len(NOS)))
            if no is None:
                return
            if no == RESERVATORIO:
                self.mensagem = "O reservatorio nao estoura. Escolha outra esquina."
            else:
                self.estourarEm(no)
            self.atualizarVisual()
            self.redesenhar()
            return

        # Botao esquerdo: abre ou fecha a valvula mais perto do clique
        if evento.button == 1:
            no = self.esquinaMaisProxima(evento.xdata, evento.ydata, self.valvulasIdx)
            if no is not None and self.rede.alternar(no):
                self.atualizarVisual()
                self.redesenhar()

    def aoTeclar(self, evento):
        if not evento.key:
            return
        tecla = evento.key.lower()
        rede = self.rede

        if tecla == "e":
            self.modoEstouro = not self.modoEstouro
            self.mensagem = ("Clique na esquina onde o cano vai estourar."
                             if self.modoEstouro else "Modo estouro desligado.")
        elif tecla in TAMANHOS:
            self.tamanho = tecla
            self.mensagem = f"Proximo estouro sera {TAMANHOS[tecla][0]}."
        elif tecla == "h":
            i = HORARIOS.index(rede.hora) if rede.hora in HORARIOS else -1
            rede.hora = HORARIOS[(i + 1) % len(HORARIOS)]
            if rede.estouro is not None:
                self.estourarEm(rede.estouro)   # refaz o estouro no novo horario
            else:
                rede.recalcular()
            self.mensagem = f"Horario mudou para {rede.hora}h."
        elif tecla == "m":
            self.automatico = not self.automatico
            self.proximaAcao = None
            self.mensagem = ("Agente automatico: ele age sozinho depois do estouro."
                             if self.automatico else "Agente manual: aperte A a cada passo.")
        elif tecla == "a":
            self.executarPassoAgente()
            self.proximaAcao = time.perf_counter() + pausaAgente
        elif tecla == "r":
            rede.reiniciar()
            self.agente.reiniciar()
            self.inicioCaminhao = None
            self.proximaAcao = None
            self.dependentesEstouro = set()
            self.reconstruirCanos()
            self.mensagem = "Rede reiniciada. Clique direito numa esquina para estourar."
        elif tecla in ("f11", "f"):
            self.definirTelaCheia(not self.telaCheia)
        elif tecla == "escape":
            self.definirTelaCheia(False)
        else:
            return

        self.atualizarVisual()
        self.redesenhar()

    def iniciarAnimacao(self):
        # Liga o timer que move as gotinhas, o relogio, o agente e o caminhao
        self.timer = self.fig.canvas.new_timer(interval=intervaloQuadro)
        self.timer.add_callback(self.quadro)
        self.timer.start()
        self.fig.canvas.mpl_connect("close_event", self.aoFechar)

    def aoFechar(self, _evento):
        # Para o timer quando a janela eh fechada
        if self.timer is not None:
            self.timer.stop()

    def agenteAutomatico(self, agora):
        # No modo automatico, o agente age sozinho: espera os minutos de
        # leitura dos sensores e da um passo a cada "pausaAgente" segundos
        rede = self.rede
        if not self.automatico or rede.estouro is None or self.agente.passo >= 4:
            return
        if rede.minuto < minutosLeitura:
            return
        if self.proximaAcao is None:
            self.proximaAcao = agora + 1.5
        if agora >= self.proximaAcao:
            self.executarPassoAgente()
            self.proximaAcao = agora + pausaAgente

    def quadro(self):
        agora = time.perf_counter()
        dt = agora - self.ultimoQuadro
        self.ultimoQuadro = agora

        # O relogio da simulacao anda enquanto o cano esta vazando
        if self.rede.vazamentoAtivo and self.rede.minuto < minutoFinal:
            self.rede.avancar(dt * velocidadeRelogio)
            self.atualizarVisual()

        self.agenteAutomatico(agora)
        self.animar(agora)
        if self.inicioCaminhao is not None:
            self.atualizarPainel()      # contador de esquinas atendidas
            self.atualizarFaixa()
        self.fig.canvas.draw_idle()

    def redesenhar(self):
        self.fig.canvas.draw_idle()


"""
PARTE 5 (DADOS DO MAPA)

COMO LER ESTAS LISTAS
NOS: cada item eh uma esquina (x, y). O numero da esquina eh a posicao
dela na lista: NOS[0] = (0.0, 0.16), NOS[1] = (0.11, 0.42), etc.
CANOS: cada item eh um trecho de rua entre duas esquinas. Por exemplo,
(291, 295) liga a esquina 291 a 295.
CONTORNO: pontos da linha que desenha a divisa do bairro.

Sao 341 esquinas e 503 trechos copiados do mapa real (OpenStreetMap), por
isso a lista eh comprida. Para trocar o reservatorio, basta mudar
RESERVATORIO na PARTE 1 usando o numero da esquina nesta lista. O estouro
nao eh fixo: voce escolhe na tela.
"""

NOS = ([
    (0.0, 0.16), (0.11, 0.42), (0.39, 1.06), (0.41, 0.4), (0.46, 0.12), (0.61, 0.11),
    (0.61, 1.54), (0.63, 1.58), (0.67, 0.97), (0.68, 1.52), (0.69, 1.56), (0.7, 0.37),
    (0.75, 1.87), (0.77, 1.9), (0.78, 1.21), (0.79, 1.94), (0.8, 1.61), (0.81, 1.98),
    (0.87, 1.46), (0.92, 0.89), (0.93, 1.75), (0.95, 1.81), (0.97, 2.33), (0.98, 0.36),
    (1.13, 2.7), (1.17, 0.83), (1.18, 7.93), (1.19, 8.12), (1.22, 2.49), (1.22, 8.5),
    (1.24, 8.9), (1.25, 9.31), (1.26, 9.63), (1.29, 3.08), (1.3, 0.06), (1.3, 0.33),
    (1.3, 1.34), (1.3, 10.02), (1.31, 1.37), (1.34, 2.74), (1.39, 1.63), (1.43, 0.76),
    (1.44, 1.88), (1.46, 2.16), (1.46, 2.99), (1.47, 10.44), (1.49, 2.16), (1.52, 10.53),
    (1.53, 3.64), (1.55, 2.36), (1.55, 7.87), (1.57, 3.25), (1.64, 1.57), (1.67, 3.5),
    (1.72, 1.87), (1.76, 3.75), (1.77, 2.58), (1.78, 10.64), (1.8, 4.34), (1.81, 0.92),
    (1.81, 10.92), (1.83, 4.48), (1.84, 3.96), (1.85, 2.83), (1.87, 10.63), (1.88, 1.5),
    (1.88, 9.21), (1.89, 1.18), (1.89, 2.53), (1.9, 5.04), (1.92, 4.16), (1.92, 10.62),
    (1.93, 7.81), (1.96, 3.09), (1.98, 9.91), (1.99, 1.87), (1.99, 2.78), (1.99, 5.73),
    (2.0, 5.78), (2.01, 5.83), (2.05, 0.53), (2.05, 1.14), (2.06, 1.18), (2.06, 3.35),
    (2.08, 3.04), (2.09, 11.3), (2.1, 6.4), (2.11, 0.0), (2.14, 1.43), (2.16, 5.79),
    (2.16, 5.84), (2.17, 3.6), (2.17, 4.08), (2.18, 2.14), (2.18, 3.3), (2.19, 7.06),
    (2.2, 4.28), (2.23, 11.49), (2.24, 4.05), (2.26, 1.12), (2.27, 1.85), (2.27, 3.55),
    (2.3, 7.75), (2.32, 2.37), (2.38, 0.26), (2.39, 1.04), (2.39, 8.43), (2.4, 1.01),
    (2.4, 1.08), (2.4, 1.09), (2.42, 2.63), (2.44, 11.95), (2.48, 1.29), (2.5, 9.13),
    (2.51, 2.88), (2.54, 12.63), (2.56, 3.93), (2.56, 4.04), (2.57, 4.25), (2.61, 1.43),
    (2.61, 3.15), (2.61, 9.82), (2.61, 13.34), (2.62, 4.94), (2.63, 3.44), (2.63, 13.53),
    (2.64, 1.62), (2.64, 13.66), (2.67, 1.65), (2.68, 14.0), (2.7, 3.65), (2.71, 3.41),
    (2.71, 5.61), (2.72, 10.5), (2.74, 1.71), (2.74, 1.84), (2.74, 5.81), (2.75, 5.85),
    (2.77, 1.63), (2.77, 3.57), (2.77, 3.63), (2.77, 3.86), (2.77, 4.24), (2.81, 1.45),
    (2.81, 6.3), (2.83, 0.67), (2.84, 0.68), (2.84, 2.01), (2.85, 11.18), (2.9, 0.8),
    (2.9, 6.96), (2.91, 1.2), (2.91, 1.57), (2.93, 9.77), (2.94, 7.28), (2.95, 1.38),
    (2.95, 1.63), (2.97, 11.88), (2.98, 0.97), (2.98, 1.37), (2.99, 1.54), (2.99, 7.66),
    (3.03, 3.55), (3.03, 10.46), (3.03, 13.03), (3.04, 3.81), (3.04, 3.93), (3.05, 4.22),
    (3.1, 8.34), (3.11, 12.55), (3.12, 1.93), (3.19, 13.01), (3.2, 9.03), (3.23, 13.24),
    (3.28, 9.72), (3.29, 0.79), (3.29, 4.38), (3.31, 3.54), (3.32, 0.78), (3.32, 3.79),
    (3.32, 3.91), (3.33, 4.2), (3.33, 13.9), (3.34, 0.77), (3.34, 0.82), (3.35, 0.82),
    (3.35, 4.85), (3.39, 10.41), (3.43, 5.49), (3.47, 5.74), (3.47, 5.78), (3.48, 11.1),
    (3.5, 1.28), (3.51, 5.74), (3.51, 5.78), (3.52, 1.32), (3.52, 1.84), (3.53, 6.2),
    (3.58, 3.53), (3.58, 11.8), (3.59, 3.79), (3.6, 3.9), (3.61, 4.19), (3.61, 6.87),
    (3.64, 5.05), (3.65, 7.17), (3.65, 7.2), (3.68, 12.47), (3.69, 1.78), (3.69, 5.45),
    (3.7, 7.56), (3.74, 1.9), (3.76, 1.9), (3.76, 1.95), (3.77, 8.24), (3.77, 13.16),
    (3.86, 3.52), (3.87, 3.95), (3.87, 8.93), (3.87, 13.83), (3.94, 4.78), (3.96, 2.51),
    (3.96, 9.62), (4.0, 8.23), (4.04, 5.39), (4.04, 5.67), (4.05, 5.71), (4.06, 10.32),
    (4.08, 2.83), (4.08, 5.67), (4.08, 5.71), (4.09, 8.9), (4.12, 13.11), (4.13, 2.97),
    (4.14, 3.51), (4.14, 3.57), (4.15, 3.03), (4.15, 3.68), (4.15, 3.78), (4.15, 6.1),
    (4.16, 6.14), (4.16, 11.01), (4.17, 2.98), (4.19, 3.03), (4.19, 13.51), (4.21, 8.19),
    (4.24, 4.37), (4.25, 6.79), (4.28, 3.68), (4.28, 11.7), (4.29, 3.78), (4.3, 3.43),
    (4.3, 7.11), (4.31, 8.87), (4.35, 7.46), (4.38, 3.66), (4.38, 12.38), (4.43, 9.91),
    (4.45, 3.86), (4.46, 8.17), (4.47, 13.06), (4.48, 3.94), (4.53, 13.47), (4.56, 8.84),
    (4.57, 13.73), (4.65, 9.52), (4.69, 9.77), (4.75, 7.88), (4.76, 4.67), (4.76, 10.23),
    (4.78, 8.12), (4.78, 13.02), (4.79, 5.62), (4.83, 13.43), (4.84, 6.0), (4.85, 6.04),
    (4.85, 10.92), (4.93, 13.25), (4.94, 6.68), (4.95, 13.41), (4.96, 11.6), (4.96, 13.47),
    (4.99, 5.27), (4.99, 7.02), (5.04, 7.36), (5.06, 12.29), (5.08, 5.49), (5.1, 5.48),
    (5.1, 5.55), (5.12, 5.59), (5.13, 5.55), (5.13, 5.64), (5.14, 8.06), (5.15, 5.59),
    (5.15, 12.96), (5.16, 5.63), (5.24, 8.75), (5.25, 13.63), (5.28, 7.33), (5.34, 9.43),
    (5.38, 8.03), (5.44, 10.14), (5.48, 6.6), (5.48, 8.72), (5.5, 6.96), (5.54, 7.29),
    (5.55, 10.83), (5.61, 6.94), (5.63, 9.63), (5.65, 11.49), (5.67, 10.11), (5.7, 7.2),
    (5.72, 7.27), (5.73, 7.2), (5.74, 12.19), (5.84, 12.87), (5.92, 8.66), (5.93, 13.54),
    (5.96, 7.95), (6.03, 9.33), (6.13, 10.05), (6.19, 8.62), (6.22, 10.74), (6.23, 12.45),
    (6.32, 11.41), (6.39, 9.28), (6.41, 9.33), (6.41, 12.08), (6.43, 9.32), (6.46, 12.41),
    (6.52, 12.77), (6.58, 9.92), (6.6, 9.91), (6.6, 9.99), (6.61, 9.98), (6.61, 10.03),
    (6.63, 10.02), (6.76, 10.59), (6.78, 10.65), (6.79, 10.59), (6.8, 10.65),
])

CANOS = ([
    (0, 1), (0, 4), (1, 2), (1, 3), (2, 6), (2, 8), (3, 8), (3, 11),
    (4, 5), (5, 34), (6, 7), (6, 9), (7, 10), (7, 12), (8, 14), (8, 19),
    (9, 10), (9, 18), (10, 38), (11, 19), (11, 23), (12, 13), (12, 15), (13, 15),
    (13, 42), (14, 18), (14, 59), (15, 17), (16, 20), (17, 22), (18, 36), (19, 25),
    (20, 21), (20, 40), (22, 24), (23, 25), (23, 35), (24, 33), (25, 41), (26, 27),
    (26, 50), (27, 29), (28, 39), (28, 43), (28, 49), (29, 30), (30, 31), (31, 32),
    (31, 66), (32, 37), (33, 48), (34, 35), (34, 87), (35, 41), (36, 38), (36, 67),
    (37, 45), (37, 74), (38, 40), (38, 82), (39, 44), (39, 56), (40, 42), (40, 52),
    (41, 59), (42, 43), (42, 54), (43, 46), (44, 51), (44, 63), (45, 47), (46, 49),
    (46, 93), (47, 57), (48, 58), (49, 93), (50, 72), (51, 53), (51, 73), (52, 54),
    (52, 65), (53, 55), (53, 83), (54, 75), (55, 62), (55, 91), (56, 68), (57, 64),
    (58, 61), (59, 67), (60, 64), (60, 71), (60, 85), (61, 69), (61, 123), (62, 70),
    (62, 130), (63, 76), (64, 71), (65, 75), (65, 88), (66, 74), (66, 113), (67, 81),
    (68, 103), (69, 77), (69, 123), (70, 92), (70, 96), (71, 133), (72, 102), (73, 84),
    (74, 121), (75, 100), (76, 110), (77, 78), (77, 132), (78, 79), (78, 89), (79, 86),
    (79, 90), (80, 104), (81, 82), (81, 105), (82, 88), (82, 99), (83, 94), (84, 114),
    (85, 97), (85, 148), (86, 95), (87, 104), (88, 100), (89, 90), (89, 136), (90, 137),
    (91, 101), (92, 96), (92, 98), (93, 103), (94, 120), (95, 102), (95, 150), (96, 118),
    (97, 111), (98, 116), (98, 117), (99, 108), (99, 126), (100, 135), (101, 124), (102, 106),
    (102, 161), (103, 110), (104, 145), (105, 107), (105, 108), (105, 149), (106, 113), (106, 168),
    (108, 109), (108, 158), (110, 114), (111, 115), (111, 157), (112, 151), (113, 121), (113, 172),
    (114, 120), (115, 122), (115, 169), (116, 117), (116, 141), (117, 118), (118, 142), (119, 155),
    (120, 131), (121, 133), (121, 153), (122, 125), (122, 173), (123, 132), (123, 186), (124, 130),
    (124, 131), (125, 127), (126, 128), (126, 143), (127, 129), (128, 134), (128, 159), (129, 182),
    (130, 140), (131, 139), (132, 136), (132, 188), (133, 148), (133, 163), (134, 156), (134, 170),
    (136, 189), (137, 144), (137, 190), (138, 152), (139, 140), (139, 162), (140, 141), (141, 142),
    (142, 167), (143, 151), (143, 155), (144, 150), (144, 197), (145, 146), (146, 149), (147, 213),
    (148, 157), (148, 191), (149, 158), (150, 154), (150, 203), (151, 159), (152, 156), (152, 160),
    (153, 163), (153, 174), (154, 161), (154, 205), (155, 159), (156, 195), (157, 169), (157, 199),
    (158, 175), (158, 192), (161, 168), (161, 210), (162, 165), (162, 177), (163, 187), (164, 171),
    (165, 166), (166, 167), (167, 181), (168, 172), (168, 214), (169, 171), (169, 207), (170, 196),
    (171, 173), (172, 174), (172, 218), (173, 182), (173, 215), (174, 187), (174, 222), (175, 178),
    (176, 186), (177, 179), (177, 198), (178, 183), (178, 184), (179, 180), (180, 181), (181, 202),
    (182, 219), (183, 185), (184, 185), (184, 192), (185, 212), (186, 188), (186, 220), (187, 191),
    (187, 227), (188, 189), (188, 209), (189, 190), (189, 193), (190, 194), (190, 197), (191, 199),
    (191, 241), (192, 195), (193, 194), (193, 225), (194, 226), (195, 208), (196, 208), (197, 203),
    (197, 239), (197, 240), (198, 200), (198, 216), (199, 207), (199, 249), (200, 201), (201, 202),
    (202, 217), (203, 205), (203, 247), (204, 209), (205, 206), (206, 210), (206, 252), (207, 215),
    (207, 256), (208, 211), (209, 224), (210, 214), (210, 254), (211, 212), (211, 213), (212, 242),
    (213, 221), (214, 218), (214, 223), (215, 219), (215, 232), (216, 217), (216, 234), (217, 238),
    (218, 222), (218, 231), (219, 264), (220, 224), (220, 246), (220, 268), (221, 228), (222, 227),
    (222, 265), (223, 231), (223, 245), (224, 229), (224, 282), (225, 226), (225, 229), (226, 230),
    (227, 241), (227, 269), (228, 233), (229, 230), (229, 288), (230, 239), (230, 272), (231, 253),
    (232, 244), (232, 260), (233, 236), (233, 242), (234, 235), (235, 237), (236, 243), (236, 251),
    (237, 238), (237, 248), (238, 250), (239, 240), (239, 274), (240, 247), (240, 275), (241, 249),
    (241, 276), (242, 243), (243, 287), (245, 253), (245, 259), (247, 252), (247, 278), (248, 250),
    (248, 251), (248, 255), (249, 256), (249, 280), (250, 258), (250, 261), (251, 255), (252, 254),
    (253, 263), (254, 259), (254, 284), (255, 258), (256, 260), (256, 285), (257, 266), (258, 261),
    (259, 263), (259, 270), (260, 262), (260, 271), (261, 268), (262, 264), (262, 273), (263, 265),
    (263, 296), (264, 297), (265, 266), (265, 299), (266, 269), (267, 270), (268, 282), (269, 276),
    (269, 301), (270, 292), (271, 273), (271, 294), (272, 274), (272, 289), (273, 279), (274, 275),
    (275, 278), (276, 280), (276, 306), (277, 279), (278, 283), (278, 302), (279, 281), (280, 285),
    (280, 309), (282, 286), (283, 284), (283, 304), (284, 292), (284, 298), (285, 294), (285, 314),
    (286, 287), (286, 288), (287, 290), (288, 289), (288, 290), (289, 291), (289, 293), (290, 293),
    (291, 295), (291, 302), (292, 296), (292, 300), (293, 295), (294, 297), (294, 315), (295, 313),
    (296, 299), (296, 303), (297, 317), (298, 300), (298, 305), (299, 301), (299, 319), (300, 303),
    (300, 318), (301, 306), (301, 310), (302, 307), (303, 316), (304, 305), (304, 307), (305, 312),
    (306, 309), (306, 322), (307, 311), (308, 310), (309, 314), (309, 324), (310, 320), (311, 312),
    (311, 313), (312, 318), (313, 328), (314, 315), (314, 327), (315, 317), (315, 330), (316, 319),
    (316, 321), (317, 330), (318, 321), (319, 320), (319, 325), (320, 322), (320, 333), (321, 325),
    (322, 324), (322, 338), (323, 329), (324, 327), (325, 326), (326, 328), (326, 331), (327, 329),
    (328, 332), (329, 330), (331, 332), (331, 333), (332, 334), (333, 334), (333, 335), (334, 336),
    (335, 336), (335, 337), (336, 339), (337, 338), (337, 339), (338, 340), (339, 340),
])

CONTORNO = ([
    (2.11, 0.0), (0.46, 0.12), (0.0, 0.16), (1.3, 10.02), (2.68, 14.0), (5.93, 13.54),
    (6.52, 12.77), (6.8, 10.65), (6.79, 10.59), (6.6, 9.91), (6.43, 9.32), (5.73, 7.2),
    (5.15, 5.59), (4.19, 3.03), (3.34, 0.77), (2.11, 0.0),
])


# PARTE 6 (INICIO)

def main():
    # Cria a rede, o agente e a tela, e mostra a janela
    rede = Rede()
    agente = Agente(rede)
    tela = Tela(rede, agente)
    tela.iniciarAnimacao()
    plt.show()


if __name__ == "__main__":
    main()

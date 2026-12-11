"""
EXTRAIR O MAPA COM OSMnx

Baixa a malha de ruas de Siqueira Campos (Aracaju) do OpenStreetMap e gera
as listas NOS, CANOS e CONTORNO no mesmo formato da PARTE 5 do
mapa_siqueira_campos2.py.

Passos:
1. graph_from_place: baixa as ruas do bairro ja como grafo
   (cruzamentos = nos, ruas = arestas, com mao unica, tipo de via etc.)
2. project_graph: troca latitude/longitude por metros
3. consolidate_intersections: junta esquinas duplicadas (rotatorias e
   canteiros centrais viram uma esquina so)
4. largest_component: tira pedacos soltos da malha, que o Dijkstra nunca
   alcancaria a partir do reservatorio
5. to_undirected: cano de agua nao tem mao unica
6. normaliza: x e y em centenas de metros, a partir do canto do bairro

Saida: mapa_osm.py (as listas) e mapa_osm.graphml (o grafo completo)
Uso:   python3 extrair_mapa.py        (precisa de internet)

As listas que o simulador usa hoje ja vieram do mapa real. Se voce gerar
de novo e copiar para a PARTE 5, os numeros das esquinas podem mudar:
confira o RESERVATORIO na PARTE 1 depois.
"""

import os

import osmnx as ox

LUGAR = "Siqueira Campos, Aracaju, Sergipe, Brazil"
ESCALA = 100.0        # metros por unidade do mapa
TOLERANCIA = 8        # metros: esquinas mais perto que isso viram uma so
SIMPLIFICAR = 20      # metros: simplifica a linha da divisa do bairro

PASTA = os.path.dirname(os.path.abspath(__file__))


def baixar():
    # Baixa as ruas e a divisa do bairro, ja em metros
    grafo = ox.graph_from_place(LUGAR, network_type="drive")
    area = ox.geocode_to_gdf(LUGAR)

    grafo = ox.project_graph(grafo)
    area = area.to_crs(grafo.graph["crs"])

    grafo = ox.consolidate_intersections(
        grafo, tolerance=TOLERANCIA, rebuild_graph=True, dead_ends=True
    )
    grafo = ox.truncate.largest_component(grafo, strongly=False)
    return grafo, area.geometry.iloc[0]


def converter(grafo, divisa):
    # Transforma o grafo do OSMnx nas listas NOS, CANOS e CONTORNO
    malha = ox.convert.to_undirected(grafo)

    # Se a divisa vier em varias partes, fica a maior
    if divisa.geom_type == "MultiPolygon":
        divisa = max(divisa.geoms, key=lambda parte: parte.area)
    divisa = divisa.simplify(SIMPLIFICAR)
    xsDivisa, ysDivisa = divisa.exterior.xy

    # Esquinas em ordem de x (como na lista original)
    nos = sorted(malha.nodes, key=lambda n: (malha.nodes[n]["x"], malha.nodes[n]["y"]))
    x0 = min(min(malha.nodes[n]["x"] for n in nos), min(xsDivisa))
    y0 = min(min(malha.nodes[n]["y"] for n in nos), min(ysDivisa))

    def normalizar(x, y):
        return (round((x - x0) / ESCALA, 2), round((y - y0) / ESCALA, 2))

    indice = {n: i for i, n in enumerate(nos)}
    listaNos = [normalizar(malha.nodes[n]["x"], malha.nodes[n]["y"]) for n in nos]
    listaCanos = sorted({
        tuple(sorted((indice[u], indice[v]))) for u, v in malha.edges() if u != v
    })
    listaContorno = [normalizar(x, y) for x, y in zip(xsDivisa, ysDivisa)]
    return listaNos, listaCanos, listaContorno


def formatar(nome, itens, porLinha=6):
    # Escreve a lista no mesmo estilo do arquivo principal
    linhas = [f"{nome} = (["]
    for i in range(0, len(itens), porLinha):
        linhas.append("    " + ", ".join(str(item) for item in itens[i:i + porLinha]) + ",")
    linhas.append("])")
    return "\n".join(linhas)


def salvar(listaNos, listaCanos, listaContorno, caminho):
    with open(caminho, "w", encoding="utf-8") as arquivo:
        arquivo.write(f'"""Gerado pelo extrair_mapa.py a partir do OpenStreetMap ({LUGAR})."""\n\n')
        arquivo.write(formatar("NOS", listaNos) + "\n\n")
        arquivo.write(formatar("CANOS", listaCanos, porLinha=8) + "\n\n")
        arquivo.write(formatar("CONTORNO", listaContorno) + "\n")


def main():
    print(f"Baixando {LUGAR} do OpenStreetMap...")
    grafo, divisa = baixar()
    ox.save_graphml(grafo, os.path.join(PASTA, "mapa_osm.graphml"))

    listaNos, listaCanos, listaContorno = converter(grafo, divisa)
    salvar(listaNos, listaCanos, listaContorno, os.path.join(PASTA, "mapa_osm.py"))

    print(f"{len(listaNos)} esquinas e {len(listaCanos)} trechos salvos em mapa_osm.py")
    print("Para usar no simulador, copie as listas para a PARTE 5 e confira o RESERVATORIO.")


if __name__ == "__main__":
    main()

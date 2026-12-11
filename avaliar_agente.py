"""
AVALIAR O AGENTE (sem abrir a tela)

Roda o agente completo em varios estouros sorteados, do mesmo jeito que na
tela: perceber e prever, localizar e isolar, re-rotear, caminhao-pipa.
Os estouros usam outra semente, diferente dos dados de treino.

Mede:
- previsao: precisao e recall de "vai ficar sem agua"
- localizacao: em quantos casos o agente achou o cano certo e conteve o vazamento
- re-roteamento: quantos dependentes cortados voltaram a ter agua
- caminhao-pipa: quantas esquinas ainda precisaram dele
- busca: quantas esquinas o A* expandiu contra o Dijkstra

Saida: resultados_agente.txt
Uso:   python3 avaliar_agente.py          (300 estouros)
       python3 avaliar_agente.py 1000
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np

from mapa_siqueira_campos2 import (
    NOS, PASTA, RESERVATORIO, Agente, Rede, minutosLeitura, vazaoEstouroDados,
)

ARQUIVO_RESULTADOS = os.path.join(PASTA, "resultados_agente.txt")


def main():
    estouros = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rede = Rede()
    agente = Agente(rede)
    rng = np.random.default_rng(2026)

    esquinas = np.array([n for n in range(len(NOS)) if n != RESERVATORIO])
    peso = 1.0 + rede.falhas[esquinas]
    peso = peso / peso.sum()

    vp = fp = fn = 0
    exato = contido = 0
    tentativas = []
    cortados = recuperados = 0
    semAgente = []
    comAgente = []
    precisaramCaminhao = 0
    expandidasA = expandidasD = 0
    comFalta = 0
    exatoComFalta = contidoComFalta = 0

    for _ in range(estouros):
        rede.hora = int(rng.integers(0, 24))
        no = int(rng.choice(esquinas, p=peso))
        rede.estourar(no, rng.uniform(*vazaoEstouroDados), rng.uniform(3.0, 10.0))
        rede.lerSensores(rng)
        rede.avancar(minutosLeitura)
        agente.reiniciar()

        # 1. Prever
        agente.executarProximoPasso()
        vp += len(agente.risco & agente.realFalta)
        fp += len(agente.risco - agente.realFalta)
        fn += len(agente.realFalta - agente.risco)

        # 2. Localizar e isolar
        agente.executarProximoPasso()
        acertou = agente.suspeito == no
        conteve = not rede.vazamentoAtivo
        exato += acertou
        contido += conteve
        tentativas.append(agente.tentativas)
        if agente.realFalta:
            comFalta += 1
            exatoComFalta += acertou
            contidoComFalta += conteve

        # 3. Re-rotear
        agente.executarProximoPasso()
        cortados += len(agente.cortados)
        recuperados += len(agente.recuperados)

        # 4. Caminhao-pipa
        agente.executarProximoPasso()
        semAgua = len(rede.semAgua - {RESERVATORIO})
        atendidas = len(agente.plano["chegada"]) if agente.plano else 0
        semAgente.append(len(agente.realFalta))
        comAgente.append(semAgua - atendidas)
        if agente.plano:
            precisaramCaminhao += semAgua > 1   # mais do que a esquina isolada
            expandidasA += agente.plano["expandidasA"]
            expandidasD += agente.plano["expandidasDijkstra"]

    precisao = vp / (vp + fp) if vp + fp else 0.0
    recall = vp / (vp + fn) if vp + fn else 0.0
    reducao = 1 - expandidasA / expandidasD if expandidasD else 0.0

    texto = "\n".join([
        f"AVALIACAO DO AGENTE ({estouros} estouros sorteados)",
        f"Modelo de previsao: {agente.nomeModelo}",
        "",
        "1. Previsao de quem fica sem agua (aos 30 min, sem o agente)",
        f"   precisao {precisao:.1%} | recall {recall:.1%}",
        "",
        "2. Localizacao do estouro",
        f"   cano certo: {exato / estouros:.1%} | vazamento contido: {contido / estouros:.1%}"
        f" | tentativas em media: {np.mean(tentativas):.2f}",
        f"   nos estouros que causam falta ({comFalta}): cano certo "
        f"{exatoComFalta / max(comFalta, 1):.1%}, contido {contidoComFalta / max(comFalta, 1):.1%}",
        "",
        "3. Re-roteamento (Dijkstra)",
        f"   dependentes cortados pela valvula: {cortados} | voltaram a ter agua: "
        f"{recuperados} ({recuperados / max(cortados, 1):.1%})",
        "",
        "4. Caminhao-pipa",
        f"   estouros em que precisou atender mais que a esquina isolada: "
        f"{precisaramCaminhao / estouros:.1%}",
        f"   A* expandiu {expandidasA} esquinas, Dijkstra {expandidasD} "
        f"({reducao:.0%} a menos com o A*)",
        "",
        "Esquinas sem agua por estouro (media)",
        f"   sem o agente: {np.mean(semAgente):.1f} | com o agente: {np.mean(comAgente):.1f}",
    ])

    print(texto)
    with open(ARQUIVO_RESULTADOS, "w", encoding="utf-8") as arquivo:
        arquivo.write(texto + "\n")


if __name__ == "__main__":
    main()

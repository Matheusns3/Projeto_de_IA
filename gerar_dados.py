"""
GERAR DADOS SIMULADOS (Synthetic Data)

Para cada cenario o script:
1. sorteia o horario, a esquina e o tamanho do estouro (canos com mais
   historico de falhas estouram mais vezes);
2. le os sensores de pressao nos minutos 0 a 3, com erro e algumas
   leituras vazias (sensor com defeito);
3. anota quais esquinas ficariam sem agua aos 30 minutos se ninguem
   fizesse nada. Essa eh a coluna "vai_faltar" (o que o modelo aprende).

Saida: dados/cenarios.csv (uma linha por esquina por cenario)
Uso:   python3 gerar_dados.py            (500 cenarios)
       python3 gerar_dados.py 1000       (outro numero de cenarios)
"""

import os
import sys
import time

import matplotlib
matplotlib.use("Agg")   # so gera dados, nao abre janela

import numpy as np
import pandas as pd

from mapa_siqueira_campos2 import (
    NOS, PASTA, RESERVATORIO, Rede, minutoFinal, montarTabela,
    pressaoMinima, vazaoEstouroDados,
)

ARQUIVO_DADOS = os.path.join(PASTA, "dados", "cenarios.csv")


def gerar(cenarios=500, semente=7):
    rede = Rede()
    rng = np.random.default_rng(semente)

    esquinas = np.array([n for n in range(len(NOS)) if n != RESERVATORIO])
    peso = 1.0 + rede.falhas[esquinas]
    peso = peso / peso.sum()

    tabelas = []
    for cenario in range(cenarios):
        rede.hora = int(rng.integers(0, 24))
        no = int(rng.choice(esquinas, p=peso))
        vazao = rng.uniform(*vazaoEstouroDados)
        abertura = rng.uniform(3.0, 10.0)

        rede.estourar(no, vazao, abertura)
        leituras = rede.lerSensores(rng)
        tabela = montarTabela(rede, leituras)

        # Rotulo: sem agua aos 30 minutos, sem ninguem agir
        final = rede.calcularPressao(minutoFinal)
        tabela["vai_faltar"] = (final[tabela.index] < pressaoMinima).astype(int)

        # Colunas de controle (NAO entram no modelo)
        dependentes = rede.dependentesDe(no) | {no}
        tabela["dependente_do_estouro"] = tabela.index.isin(list(dependentes)).astype(int)
        tabela.insert(0, "cenario", cenario)
        tabela.insert(1, "esquina_estouro", no)
        tabela.insert(2, "hora", rede.hora)
        tabela.insert(3, "vazao_estouro", round(vazao, 2))

        tabelas.append(tabela.reset_index())

    return pd.concat(tabelas, ignore_index=True).round(3)


def main():
    cenarios = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    inicio = time.time()
    dados = gerar(cenarios)

    os.makedirs(os.path.dirname(ARQUIVO_DADOS), exist_ok=True)
    dados.to_csv(ARQUIVO_DADOS, index=False)

    positivos = dados["vai_faltar"].sum()
    dependentes = dados.loc[dados["vai_faltar"] == 1, "dependente_do_estouro"].mean()
    comFalta = dados.groupby("cenario")["vai_faltar"].max().mean()
    vazias = dados["pressao_min3"].isna().mean()

    print(f"Arquivo: {ARQUIVO_DADOS}")
    print(f"Cenarios: {cenarios} | linhas: {len(dados)} | tempo: {time.time() - inicio:.1f} s")
    print(f"Esquinas que vao ficar sem agua: {positivos} ({positivos / len(dados):.1%} das linhas)")
    print(f"Cenarios em que alguma esquina fica sem agua: {comFalta:.0%}")
    print(f"Dessas esquinas, dependentes do cano estourado: {dependentes:.0%}")
    print(f"Leituras vazias (sensor com defeito): {vazias:.1%}")


if __name__ == "__main__":
    main()

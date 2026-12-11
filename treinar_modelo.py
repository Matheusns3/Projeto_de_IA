"""
TREINAR O MODELO DE PREVISAO (Scikit-learn)

Pergunta que o modelo responde: "olhando a pressao dos 3 primeiros minutos
depois de um estouro, esta esquina vai ficar sem agua?" (1 = sim, 0 = nao)

O script compara tres jeitos de responder:
1. Regra simples: "vai faltar se a pressao caiu mais que X%"
   (X escolhido nos dados de treino). Eh o que se faria sem IA.
2. Regressao Logistica: o modelo baseline do projeto.
3. Random Forest: um modelo mais forte, so para comparar.

Pre-processamento (dentro de um Pipeline, calculado so com o treino):
- imputacao: leituras vazias viram a media da coluna (SimpleImputer)
- normalizacao: StandardScaler, para nenhuma coluna pesar mais so pela escala

Treino e teste sao separados POR CENARIO: as esquinas de um mesmo estouro
ficam todas no treino ou todas no teste.

Entrada: dados/cenarios.csv (rode antes o gerar_dados.py)
Saida:   modelo_falta_agua.joblib (o agente usa na tela)
         resultados_modelo.txt
Uso:     python3 treinar_modelo.py              (o agente usa a Regressao Logistica)
         python3 treinar_modelo.py floresta     (o agente usa a Random Forest)
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mapa_siqueira_campos2 import ARQUIVO_MODELO, FEATURES, PASTA

ARQUIVO_DADOS = os.path.join(PASTA, "dados", "cenarios.csv")
ARQUIVO_RESULTADOS = os.path.join(PASTA, "resultados_modelo.txt")


def melhorLimiar(valores, y):
    # Limiar que da o maior F1 (equilibrio entre precisao e recall)
    candidatos = np.unique(np.quantile(valores, np.linspace(0.80, 0.999, 300)))
    notas = [f1_score(y, valores >= c, zero_division=0) for c in candidatos]
    return float(candidatos[int(np.argmax(notas))])


def avaliar(nome, y, previsto, probabilidade=None):
    vn, fp, fn, vp = confusion_matrix(y, previsto).ravel()
    return {
        "modelo": nome,
        "precisao": precision_score(y, previsto, zero_division=0),
        "recall": recall_score(y, previsto),
        "f1": f1_score(y, previsto),
        "roc_auc": roc_auc_score(y, probabilidade) if probabilidade is not None else np.nan,
        "acertou_falta (VP)": vp,
        "alarme_falso (FP)": fp,
        "nao_viu_falta (FN)": fn,
        "acertou_normal (VN)": vn,
    }


def main():
    if not os.path.exists(ARQUIVO_DADOS):
        sys.exit("Rode antes: python3 gerar_dados.py")

    dados = pd.read_csv(ARQUIVO_DADOS)
    X = dados[FEATURES]
    y = dados["vai_faltar"].to_numpy()

    divisao = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    treino, teste = next(divisao.split(X, y, groups=dados["cenario"]))
    Xtreino, Xteste = X.iloc[treino], X.iloc[teste]
    ytreino, yteste = y[treino], y[teste]

    resultados = []

    # 1. Regra simples: queda percentual acima de um limiar
    quedaTreino = Xtreino["queda_pct"].fillna(0).to_numpy()
    quedaTeste = Xteste["queda_pct"].fillna(0).to_numpy()
    limiarRegra = melhorLimiar(quedaTreino, ytreino)
    resultados.append(avaliar(
        f"Regra simples (queda >= {limiarRegra:.0%})", yteste, quedaTeste >= limiarRegra
    ))

    # 2. Regressao Logistica (baseline)
    logistica = Pipeline([
        ("imputacao", SimpleImputer(strategy="mean")),
        ("normalizacao", StandardScaler()),
        ("modelo", LogisticRegression(class_weight="balanced", max_iter=3000)),
    ])
    logistica.fit(Xtreino, ytreino)
    limiarLogistica = melhorLimiar(logistica.predict_proba(Xtreino)[:, 1], ytreino)
    probLogistica = logistica.predict_proba(Xteste)[:, 1]
    resultados.append(avaliar(
        "Regressao Logistica", yteste, probLogistica >= limiarLogistica, probLogistica
    ))

    # 3. Random Forest (comparacao)
    floresta = Pipeline([
        ("imputacao", SimpleImputer(strategy="mean")),
        ("modelo", RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=-1, random_state=0,
        )),
    ])
    floresta.fit(Xtreino, ytreino)
    limiarFloresta = melhorLimiar(floresta.predict_proba(Xtreino)[:, 1], ytreino)
    probFloresta = floresta.predict_proba(Xteste)[:, 1]
    resultados.append(avaliar(
        "Random Forest", yteste, probFloresta >= limiarFloresta, probFloresta
    ))

    tabela = pd.DataFrame(resultados).set_index("modelo")

    # Peso de cada coluna na Regressao Logistica (dados normalizados)
    pesos = pd.Series(
        logistica.named_steps["modelo"].coef_[0], index=FEATURES
    ).sort_values(key=np.abs, ascending=False)

    # Importancia de cada coluna na Random Forest
    importancia = pd.Series(
        floresta.named_steps["modelo"].feature_importances_, index=FEATURES
    ).sort_values(ascending=False)

    # Qual modelo o agente vai usar na tela
    usarFloresta = len(sys.argv) > 1 and sys.argv[1].lower() == "floresta"
    pacote = {
        "modelo": floresta if usarFloresta else logistica,
        "limiar": limiarFloresta if usarFloresta else limiarLogistica,
        "limiarRegra": limiarRegra,
        "nome": "Random Forest" if usarFloresta else "Regressao Logistica",
        "features": FEATURES,
    }
    joblib.dump(pacote, ARQUIVO_MODELO)

    with pd.option_context("display.width", 140, "display.max_columns", 20,
                           "display.float_format", "{:.3f}".format):
        texto = "\n".join([
            "RESULTADOS DO MODELO (dados de teste)",
            f"Linhas de treino: {len(treino)} | de teste: {len(teste)} | "
            f"cenarios de teste: {dados['cenario'].iloc[teste].nunique()}",
            f"Esquinas que ficam sem agua no teste: {yteste.sum()} ({yteste.mean():.1%})",
            "",
            tabela.to_string(),
            "",
            f"Limiar da Regressao Logistica: {limiarLogistica:.3f} | "
            f"da Random Forest: {limiarFloresta:.3f}",
            "",
            "Peso de cada coluna na Regressao Logistica (maior = mais importante):",
            pesos.to_string(),
            "",
            "Importancia de cada coluna na Random Forest:",
            importancia.to_string(),
            "",
            f"Modelo salvo para o agente: {pacote['nome']} -> {ARQUIVO_MODELO}",
        ])

    print(texto)
    with open(ARQUIVO_RESULTADOS, "w", encoding="utf-8") as arquivo:
        arquivo.write(texto + "\n")


if __name__ == "__main__":
    main()

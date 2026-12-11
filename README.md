# Rede de água de Siqueira Campos: simulador com agente

Simula a rede de abastecimento do bairro Siqueira Campos (Aracaju) sobre a malha real de ruas. Você escolhe onde um cano estoura, e um agente age sozinho, um passo a cada poucos segundos:

1. **percebe e prevê** quais esquinas vão ficar sem água, a partir das pressões dos primeiros minutos (Regressão Logística);
2. **localiza e isola** o cano estourado, fechando a válvula dele;
3. **re-roteia** a água pela malha com Dijkstra, para os dependentes que ficaram cortados;
4. **manda o caminhão-pipa**, com rota calculada por A*, para quem continuou sem água.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `mapa_siqueira_campos1.py` | versão original (não foi alterada) |
| `mapa_siqueira_campos2.py` | simulador: rede, pressão, estouro, agente e tela |
| `gerar_dados.py` | gera os dados simulados em `dados/cenarios.csv` |
| `treinar_modelo.py` | treina e compara os modelos, salva `modelo_falta_agua.joblib` |
| `avaliar_agente.py` | roda o agente em 300 estouros e mede o desempenho |
| `extrair_mapa.py` | baixa o mapa do OpenStreetMap com OSMnx |
| `requirements.txt` | bibliotecas necessárias |

## Como rodar

O nome da pasta tem um espaço no final (`IA `), então use aspas no `cd`:

```bash
cd ~/Projetos/"IA "
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 gerar_dados.py        # cerca de 5 s
python3 treinar_modelo.py     # cerca de 15 s
python3 avaliar_agente.py     # cerca de 5 s
python3 mapa_siqueira_campos2.py
```

O simulador também abre sem o modelo treinado. Nesse caso o agente usa a regra simples de queda de pressão, e o painel avisa.

## Controles da tela

| Ação | O que acontece |
|---|---|
| Clique direito numa esquina | o cano estoura ali (no Mac: clique com dois dedos ou Control + clique) |
| `E` e depois clique numa esquina | também estoura, sem precisar do botão direito |
| `1`, `2`, `3` | tamanho do próximo estouro: pequeno, médio, grande |
| `H` | muda o horário (3h, 7h, 14h, 19h). O consumo muda, e um estouro em andamento recomeça |
| `M` | alterna o agente entre automático (padrão: age sozinho) e manual |
| `A` | no modo manual, o agente executa o próximo passo (a partir do minuto 3 depois do estouro) |
| Clique esquerdo numa válvula | abre ou fecha a válvula na mão |
| `R` | reinicia |
| `F11` ou `F` / `Esc` | liga ou desliga a tela cheia |

## O que aparece na tela quando o agente age

Uma faixa no alto da tela diz em que passo o agente está e o que ele acabou de fazer, e o painel da esquerda guarda o histórico.

| Passo | Cor da faixa | O que muda no mapa |
|---|---|---|
| Estouro | laranja | anel laranja pulsando e a etiqueta "cano estourado"; a pressão cai ali e nos dependentes |
| 1. Prever | roxo | anéis roxos nas esquinas que vão ficar sem água, muitas delas ainda com água |
| 2. Isolar | vermelho | X vermelho e a etiqueta "o agente fechou esta válvula"; o anel do estouro fica verde |
| 3. Re-rotear | verde | o caminho novo da água aparece em verde, e os canos dos dependentes voltam a ficar azuis |
| 4. Caminhão-pipa | amarelo | a rota tracejada e o caminhão andando; cada esquina atendida fica verde |
| Fim | verde | quantas esquinas ficariam sem água sem o agente e quantas ficaram com ele |

Para ver o caminhão atender várias esquinas, estoure um cano **médio ou grande às 19h** perto do reservatório, por exemplo na esquina 224 ou 189.

## Como a simulação funciona

**Rede.** São 341 esquinas e 503 trechos do mapa real. A água sai do reservatório (esquina 190), e cada esquina recebe água de um "pai". O Dijkstra escolhe o caminho mais curto, e a malha vira uma árvore de abastecimento. Os **dependentes** de uma esquina são todas as esquinas que recebem água passando por ela.

**Pressão.** A pressão de cada esquina é a do reservatório (40 mca) menos as perdas no caminho. Cada cano foi dimensionado para a vazão que leva no dia a dia: canos de tronco são grossos e canos de ponta são finos. A perda cresce com (vazão / vazão de projeto)^1,85 (expoente de Hazen-Williams). Abaixo de **10 mca** a esquina conta como sem água, que é a pressão mínima da NBR 12218.

**Estouro.** A água que escapa aumenta a vazão no caminho até o rombo, e a pressão no ponto do estouro despenca. Como os dependentes recebem água por ali, **todos eles caem junto**. O estouro abre aos poucos (alguns minutos até a vazão total).

**Re-roteamento.** Quando o agente fecha a válvula, os dependentes ficam cortados. O Dijkstra é recalculado sem aquela esquina, e quem tiver outro caminho volta a receber água. O caminho novo passa por canos que não foram feitos para essa vazão, então em horário de pico a pressão pode não ser suficiente. Esses casos vão para o caminhão.

**Dados simulados (NumPy).** Cada esquina tem uma densidade de consumo e um histórico de falhas sorteados com semente fixa. Os canos com mais falhas estouram mais nos cenários gerados. Os sensores de pressão têm erro de ±0,3 mca e 2% de leituras vazias.

## O agente (descrição PEAS)

| | |
|---|---|
| **Desempenho** | esquinas sem água, vazamento contido, dependentes recuperados, tamanho da rota |
| **Ambiente** | malha real de Siqueira Campos, consumo variando por horário |
| **Atuadores** | válvulas e caminhão-pipa |
| **Sensores** | pressão em cada esquina e medidor de vazão na saída do reservatório |

- **Previsão.** O modelo recebe uma linha por esquina com as pressões dos minutos 0 a 3, a queda, a velocidade da queda, a **queda do pai** e dos vizinhos (dependência), a profundidade na árvore, o número de dependentes e o consumo do horário.
- **Localização.** O estouro fica onde a queda de pressão "salta": a esquina que caiu muito mais do que o pai dela. Os dependentes caem junto, então o salto deles é quase zero. Se o medidor da saída mostrar que o vazamento continua, o agente reabre a válvula e tenta o próximo suspeito, até 3 vezes.
- **Caminhão-pipa.** O caminhão sai do reservatório, vai sempre para a esquina sem água mais próxima e usa A* (distância em linha reta como heurística) para achar o caminho pelas ruas. Cada viagem atende até 15 esquinas.

## Tecnologias e onde cada uma entra

| Biblioteca | Uso no projeto |
|---|---|
| **OSMnx** | `extrair_mapa.py`: baixa ruas e divisa do bairro, converte para metros, junta esquinas duplicadas e tira pedaços soltos |
| **NetworkX** | grafo da rede, Dijkstra da árvore de abastecimento e do re-roteamento, vizinhos e dependentes |
| **NumPy** | dados simulados (densidade, histórico de falhas, tamanho e horário dos estouros, ruído dos sensores) e cálculo das gotinhas |
| **Pandas** | tabela de features por esquina (`montarTabela`) e o dataset `dados/cenarios.csv` |
| **Scikit-learn** | Pipeline com imputação pela média (SimpleImputer) e normalização (StandardScaler), Regressão Logística, Random Forest, divisão por cenário (GroupShuffleSplit) e métricas |
| **Matplotlib** | tela interativa: mapa, animação, cliques e teclas |

## Resultados de referência

Números obtidos ao rodar os scripts, que podem variar um pouco de máquina para máquina.

**Modelo** (`resultados_modelo.txt`, 125 cenários de teste, 2,5% das esquinas ficam sem água):

| Modelo | Precisão | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Regra simples (queda ≥ 22%) | 0,846 | 0,859 | 0,853 | — |
| Regressão Logística (baseline) | 0,831 | 0,864 | 0,847 | 0,998 |
| Random Forest | 0,866 | 0,855 | 0,860 | 0,998 |

A Regressão Logística empata com uma regra bem calibrada, porque a queda de pressão é o sinal dominante. A Random Forest ganha um pouco e dá peso às colunas de dependência (queda do pai e dos vizinhos). Para o agente usar a Random Forest: `python3 treinar_modelo.py floresta`.

**Agente** (`resultados_agente.txt`, 300 estouros):

- Previsão: precisão de 86,7% e recall de 87,0%.
- Cano certo em 89% dos estouros, e vazamento contido em 92,7%. Nos estouros que causam falta de água, contido em 95,1%.
- Re-roteamento: 85% dos dependentes cortados voltam a ter água.
- O A* expande 74% menos esquinas que o Dijkstra.
- Esquinas sem água por estouro, em média: **11,6 sem o agente, 1,7 com o agente**.

## Limitações (para o relatório)

- A hidráulica é simplificada. A água segue uma árvore (o caminho mais curto), enquanto numa rede real ela se divide pelos ciclos. Para uma simulação hidráulica completa existe o EPANET (em Python, a biblioteca WNTR).
- Pressão, consumo e histórico de falhas são simulados, porque dados reais de saneamento por esquina não são públicos.
- O mapa usa as coordenadas normalizadas da lista original. O `extrair_mapa.py` refaz a extração, mas a numeração das esquinas pode mudar.

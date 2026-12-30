# =============================================================================
# OWL - Passo 4: que regiões da lâmina influenciam o score?
#
# Pergunta principal da proposta: se removermos as regiões que o modelo
# considera MAIS influentes, a previsão muda mais do que se removermos
# regiões ALEATÓRIAS do mesmo tamanho?
#
# Como o score do paciente vem da MÉDIA dos recortes, a ideia é simples:
#   1. tiramos um grupo de 50 recortes vizinhos (uma "região");
#   2. recalculamos a média com os recortes que sobram;
#   3. recalculamos o score com o MESMO modelo e vemos quanto mudou.
#
# Usamos o modelo do passo 3 e só os pacientes de TESTE (o modelo nunca os
# viu no treino).
# Atenção: as explicações descrevem o comportamento do modelo. Não provam
# que uma região é biologicamente importante.
# Correr com:  python 4_mapas_influencia.py      (cerca de 1 minuto)
# =============================================================================

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

tamanho_grupo = 50     # recortes por região
n_regioes = 5          # removemos até 5 regiões (250 recortes)
n_aleatorias = 100     # sorteios de regiões aleatórias por paciente
rng = np.random.default_rng(42)
os.makedirs("resultados/figuras/mapas", exist_ok=True)


# -----------------------------------------------------------------------------
# Passo 1: carregar o modelo do passo 3
#   score = theta^T z,   z = (média dos recortes - média do treino) / desvio do treino
# -----------------------------------------------------------------------------
modelo = np.load("resultados/modelo_cox.npz")
casos_teste = modelo["casos_teste"]
print("Pacientes de teste:", len(casos_teste))

def pontuar(media_recortes):
    z = (media_recortes - modelo["media"]) / modelo["desvio"]
    return z @ modelo["pesos"]


# -----------------------------------------------------------------------------
# Passo 2: para cada paciente de teste
# -----------------------------------------------------------------------------
linhas = []
for caso in casos_teste:
    # recortes válidos (sem vidro) e as suas coordenadas na lâmina
    pasta = f"resultados_piloto/{caso}/piloto_v1_1000"
    dados = np.load(f"{pasta}/caracteristicas.npz")
    validos = pd.read_csv(f"{pasta}/qualidade_recortes.csv")["excluir"].values == 0
    X_rec = dados["caracteristicas"][validos].astype(float)
    coords = dados["coordenadas"][validos].astype(float)
    n = len(X_rec)
    score_original = pontuar(X_rec.mean(axis=0))

    # 2a. Regiões: para cada recorte, os 50 recortes mais próximos
    #     (distância euclidiana entre coordenadas, incluindo o próprio)
    vizinhos = np.zeros((n, tamanho_grupo), dtype=int)
    for c in range(n):
        distancias = np.sqrt(((coords - coords[c]) ** 2).sum(axis=1))   # distância de cada recorte ao recorte c
        vizinhos[c] = np.argsort(distancias)[:tamanho_grupo]           # os 50 mais próximos

    # 2b. Influência de cada região: remover a região e medir
    #     delta = score sem a região - score original
    #     delta < 0: a região empurrava o risco para cima
    #     delta > 0: a região empurrava o risco para baixo
    deltas = np.zeros(n)
    for c in range(n):
        removidos = np.zeros(n, dtype=bool)
        removidos[vizinhos[c]] = True
        deltas[c] = pontuar(X_rec[~removidos].mean(axis=0)) - score_original

    # 2c. Remoção progressiva de regiões SEM sobreposição, até 5 regiões.
    #     Medimos a MUDANÇA do score em valor absoluto, |score depois - score
    #     original|, tal como no script 5 (assim os dois são comparáveis):
    #       influentes: pela ordem das regiões que mais puxam o risco para
    #       cima (delta mais negativo), como antes;
    #       aleatórias: regiões ao acaso, repetido 100 vezes.
    mudancas = []
    for k in range(1 + n_aleatorias):
        if k == 0:
            ordem = np.argsort(deltas)            # mais influentes primeiro
        else:
            ordem = rng.permutation(n)            # ordem aleatória
        removidos = np.zeros(n, dtype=bool)
        mudanca = []
        for c in ordem:
            if removidos[vizinhos[c]].any():      # evita regiões sobrepostas
                continue
            removidos[vizinhos[c]] = True
            mudanca.append(abs(pontuar(X_rec[~removidos].mean(axis=0)) - score_original))
            if len(mudanca) == n_regioes:
                break
        mudancas.append(mudanca)
    mudancas = np.array(mudancas)
    influentes = mudancas[0]
    aleatorias = mudancas[1:]

    linhas.append([caso, score_original, influentes[-1],
                   aleatorias[:, -1].mean(), np.percentile(aleatorias[:, -1], 95)])

    # 2d. Mapa de influência de cada paciente de teste (pasta mapas/)
    limite = np.abs(deltas).max()
    plt.figure(figsize=(7, 6))
    plt.scatter(coords[:, 0], coords[:, 1], c=deltas, cmap="coolwarm_r", vmin=-limite, vmax=limite, s=12)
    plt.colorbar(label="Δ score ao remover a região centrada aqui")
    plt.gca().invert_yaxis()                  # nas imagens, o y cresce para baixo
    plt.gca().set_aspect("equal")
    plt.title(f"{caso}\nvermelho = aumenta o risco, azul = diminui")
    plt.savefig(f"resultados/figuras/mapas/4_mapa_{caso}.png", dpi=150)
    plt.close()

    # 2e. Curva de remoção só para o primeiro paciente de teste, como exemplo
    if caso == casos_teste[0]:
        recortes_removidos = tamanho_grupo * np.arange(1, n_regioes + 1)
        p05, p95 = np.percentile(aleatorias, [5, 95], axis=0)
        plt.fill_between(recortes_removidos, p05, p95, color="gray", alpha=0.3, label="Aleatórias (percentil 5 a 95)")
        plt.plot(recortes_removidos, aleatorias.mean(axis=0), "k--", label="Aleatórias (média)")
        plt.plot(recortes_removidos, influentes, "ro-", label="Mais influentes")
        plt.xlabel("Recortes removidos")
        plt.ylabel("Mudança do score (valor absoluto)")
        plt.title(caso)
        plt.legend()
        plt.savefig(f"resultados/figuras/4_remocao_{caso}.png", dpi=150)
        plt.close()

    print(caso, "feito")


# -----------------------------------------------------------------------------
# Passo 3: todos os pacientes de teste juntos (remoção de 250 recortes)
# Pontos acima da diagonal: as regiões que o modelo destaca mudam a previsão
# mais do que regiões ao acaso (o mapa é fiel ao modelo).
# Cuidado: as regiões influentes foram escolhidas por baixarem o score, por
# isso é de esperar que ganhem; o interessante é QUANTO ganham.
# -----------------------------------------------------------------------------
ablacao = pd.DataFrame(linhas, columns=["case_id", "score_original", "mudanca_influentes",
                                        "mudanca_aleatoria_media", "mudanca_aleatoria_p95"])
ablacao.to_csv("resultados/ablacao_teste.csv", index=False)

plt.figure(figsize=(6, 6))
plt.scatter(ablacao["mudanca_aleatoria_p95"], ablacao["mudanca_influentes"], s=15)
maximo = ablacao[["mudanca_aleatoria_p95", "mudanca_influentes"]].values.max()
plt.plot([0, maximo], [0, maximo], "k--", label="y = x")
plt.xlabel("Mudança com remoções aleatórias (percentil 95)")
plt.ylabel("Mudança com as regiões mais influentes")
plt.title("Remoção de 250 recortes, um ponto por paciente de teste")
plt.legend()
plt.savefig("resultados/figuras/4_influentes_vs_aleatorias.png", dpi=150)
plt.close()

print("Pacientes acima do percentil 95 das aleatórias:",
      (ablacao["mudanca_influentes"] > ablacao["mudanca_aleatoria_p95"]).sum(), "de", len(ablacao))

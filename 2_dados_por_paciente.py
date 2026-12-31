# =============================================================================
# OWL - Passo 2: uma linha por paciente
#
# Cada lâmina tem 1 000 recortes e cada recorte tem 768 números, mas o modelo
# precisa de UMA linha por paciente. A solução mais simples: a MÉDIA dos
# vetores dos recortes válidos (os que não são vidro).
#
#     x_paciente = (1/n) * soma de x_i      (cada x_i tem 768 valores)
#
# Depois juntamos o desfecho de cada paciente:
#   event           = 1 recorrência observada, 0 sem recorrência até ao fim do seguimento
#   follow_up_years = anos até à recorrência ou até ao último seguimento
#
# Lê automaticamente TODAS as lâminas que estão em resultados_piloto/,
# por isso quando chegam lâminas novas basta voltar a correr.
# Correr com:  python 2_dados_por_paciente.py
# =============================================================================

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("resultados/figuras", exist_ok=True)


# -----------------------------------------------------------------------------
# Passo 1: os rótulos (tempo e evento) dos 508 pacientes do desafio
# Tiramos o ".tif" do nome para ligar ao nome das pastas.
# -----------------------------------------------------------------------------
rotulos = pd.read_csv("dados/training_labels.csv")
rotulos["case_id"] = rotulos["case_id"].str.replace(".tif", "")
print(rotulos.head())


# -----------------------------------------------------------------------------
# Passo 2: média dos recortes válidos, para cada lâmina
# -----------------------------------------------------------------------------
linhas = []
for pasta in sorted(glob.glob("resultados_piloto/*/piloto_v1_1000")):
    caso = os.path.basename(os.path.dirname(pasta))
    dados = np.load(f"{pasta}/caracteristicas.npz")
    qualidade = pd.read_csv(f"{pasta}/qualidade_recortes.csv")

    # confirmar que os dois ficheiros têm os recortes pela mesma ordem
    assert (qualidade["ficheiro"].values == dados["ficheiros"]).all(), caso

    validos = qualidade["excluir"].values == 0
    media = dados["caracteristicas"][validos].mean(axis=0, dtype=np.float64)
    linhas.append([caso, validos.sum()] + list(media))

colunas = ["case_id", "recortes_validos"]
for j in range(768):
    colunas.append(f"phikon_{j:03d}")        # phikon_000, phikon_001, ..., phikon_767
pacientes = pd.DataFrame(linhas, columns=colunas)
pacientes = rotulos.merge(pacientes, on="case_id")   # só ficam os pacientes já processados

print("Tabela:", pacientes.shape)
print("Recorrências observadas:", pacientes["event"].sum(), "de", len(pacientes))
print("Recortes válidos por paciente: mínimo", pacientes["recortes_validos"].min(),
      "| mediana", pacientes["recortes_validos"].median(), "| máximo", pacientes["recortes_validos"].max())
print("Recortes excluídos (vidro) no total:", 1000 * len(pacientes) - pacientes["recortes_validos"].sum())


# -----------------------------------------------------------------------------
# Passo 3: olhar para os dados
#   - quantos recortes ficaram válidos por paciente;
#   - como se distribui o tempo de seguimento. Os pacientes censurados
#     (event = 0) saíram do estudo sem recorrência: só sabemos que até esse
#     tempo não houve recorrência.
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(pacientes["recortes_validos"], bins=20)
ax[0].set_xlabel("Recortes válidos por paciente")
ax[0].set_ylabel("Número de pacientes")

com = pacientes.loc[pacientes["event"] == 1, "follow_up_years"]
sem = pacientes.loc[pacientes["event"] == 0, "follow_up_years"]
ax[1].hist([com, sem], bins=np.arange(0, 30, 2),
           label=[f"Recorrência ({len(com)})", f"Censurado ({len(sem)})"])
ax[1].set_ylabel("Número de pacientes")
ax[1].set_xlabel("Anos de seguimento")
ax[1].legend()
plt.tight_layout()
plt.savefig("resultados/figuras/2_dados.png", dpi=150)
plt.close()


# -----------------------------------------------------------------------------
# Passo 4: guardar
# -----------------------------------------------------------------------------
pacientes.to_csv("resultados/pacientes.csv", index=False)
print("Guardado em resultados/pacientes.csv")

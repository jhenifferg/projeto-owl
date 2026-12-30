# =============================================================================
# OWL - Passo 5: atenção em vez da média (Multiple Instance Learning)
#
# No passo 2 o vetor do paciente era a MÉDIA dos recortes: todos pesam 1/n.
# O professor sugeriu explorar atenção (Ilse et al., 2018, "Attention-based
# Deep Multiple Instance Learning"): uma pequena rede neuronal dá um PESO a_i a
# cada recorte e o vetor do paciente passa a ser uma média PONDERADA:
#
#     s_i = w^T tanh(V x_i)            pontuação de cada recorte (camada escondida tanh)
#     a_i = exp(s_i) / soma_j exp(s_j)  softmax: os pesos são positivos e somam 1
#     h   = soma_i a_i x_i              vetor do paciente
#     risco = theta^T h                 igual ao Cox do passo 3
#
# Se todos os a_i forem iguais (1/n), isto é EXATAMENTE o modelo do passo 3.
# A diferença é que a rede aprende quais recortes importam.
#
# Matéria das aulas: redes neuronais (camada escondida, tanh, softmax,
# descida do gradiente com backpropagation), regularização (weight decay =
# penalização ridge nos pesos), conjunto de validação e paragem antecipada
# (early stopping) contra o sobreajuste.
#
# Usa a MESMA divisão treino/teste do passo 3, para comparar o C-index.
# Precisa de ter corrido o passo 2 (resultados/pacientes.csv).
# Correr com:  python 5_atencao.py      (alguns minutos)
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
rng = np.random.default_rng(42)

# Parâmetros fixos. A taxa de aprendizagem foi escolhida olhando só para a
# curva de validação (nunca para o teste). Não foram afinados mais.
n_escondida = 64        # neurónios da camada escondida da atenção
taxa = 1e-4             # taxa de aprendizagem (learning rate), pequena para aprender devagar
weight_decay = 1e-2     # regularização ridge nos pesos da rede
n_epocas = 200          # número máximo de passagens pelo treino


# -----------------------------------------------------------------------------
# Passo 1: carregar os recortes válidos de cada paciente
# Desta vez NÃO fazemos a média: cada paciente fica com a sua matriz
# (n_recortes_validos x 768).
# -----------------------------------------------------------------------------
pacientes = pd.read_csv("resultados/pacientes.csv")
casos = pacientes["case_id"].to_numpy(dtype=str)
tempo = pacientes["follow_up_years"].values
evento = pacientes["event"].values

recortes = []           # lista: um array (n_i x 768) por paciente
coordenadas = []
for caso in casos:
    pasta = f"resultados_piloto/{caso}/piloto_v1_1000"
    dados = np.load(f"{pasta}/caracteristicas.npz")
    validos = pd.read_csv(f"{pasta}/qualidade_recortes.csv")["excluir"].values == 0
    recortes.append(dados["caracteristicas"][validos])
    coordenadas.append(dados["coordenadas"][validos].astype(float))
print("Pacientes:", len(recortes))


# -----------------------------------------------------------------------------
# Passo 2: a mesma divisão treino / teste do passo 3
# Os mesmos argumentos de train_test_split dão exatamente os mesmos pacientes.
# Depois separamos ainda 20 % do treino para VALIDAÇÃO (para a paragem
# antecipada). O teste só é usado uma vez, no fim.
# -----------------------------------------------------------------------------
indices = np.arange(len(casos))
idx_treino, idx_teste = train_test_split(indices, test_size=0.2, stratify=evento, random_state=42)
idx_treino, idx_valid = train_test_split(idx_treino, test_size=0.2, stratify=evento[idx_treino], random_state=42)
print("Treino:", len(idx_treino), "| validação:", len(idx_valid), "| teste:", len(idx_teste))

# Padronização (HW1) com a média e o desvio dos recortes do TREINO
recortes_treino = []
for i in idx_treino:
    recortes_treino.append(recortes[i])
todos_treino = np.concatenate(recortes_treino)     # todos os recortes do treino numa só tabela
media = todos_treino.mean(axis=0)
desvio = todos_treino.std(axis=0)
Z = []
for r in recortes:
    Z.append(torch.tensor((r - media) / desvio, dtype=torch.float32))


# -----------------------------------------------------------------------------
# Passo 3: a rede de atenção
# -----------------------------------------------------------------------------
V = torch.nn.Linear(768, n_escondida)            # camada escondida
w = torch.nn.Linear(n_escondida, 1, bias=False)  # pontuação de cada recorte
theta = torch.nn.Linear(768, 1, bias=False)      # pesos do Cox
parametros = list(V.parameters()) + list(w.parameters()) + list(theta.parameters())

def prever(z):
    """Devolve o risco do paciente e os pesos de atenção dos seus recortes."""
    s = w(torch.tanh(V(z)))[:, 0]       # uma pontuação por recorte
    a = torch.softmax(s, dim=0)         # pesos de atenção (somam 1)
    h = a @ z                           # média ponderada -> vetor de 768
    return theta(h)[0], a


# -----------------------------------------------------------------------------
# Passo 4: a função de custo do Cox (menos log-verosimilhança parcial)
# Para cada paciente i com recorrência, compara o seu risco com o de todos os
# que ainda estavam em seguimento nesse momento (t_j >= t_i):
#     custo = - média sobre os eventos de [ risco_i - log( soma_{t_j >= t_i} exp(risco_j) ) ]
# É o mesmo critério que o scikit-survival usa no passo 3.
# -----------------------------------------------------------------------------
def custo_cox(riscos, t, e):
    t = torch.tensor(t, dtype=torch.float32)
    e = torch.tensor(e, dtype=torch.float32)
    ordem = torch.argsort(t, descending=True)               # do maior tempo para o menor
    riscos, e = riscos[ordem], e[ordem]
    log_soma = torch.logcumsumexp(riscos, dim=0)            # log soma de exp(risco_j) com t_j >= t_i
    return -((riscos - log_soma) * e).sum() / e.sum()


# o mesmo C-index do passo 3
def c_index(tempo, evento, risco):
    concordantes = 0.0
    comparaveis = 0
    for i in range(len(tempo)):
        if evento[i] == 1:
            for j in range(len(tempo)):
                if tempo[j] > tempo[i]:
                    comparaveis += 1
                    if risco[i] > risco[j]:
                        concordantes += 1
                    elif risco[i] == risco[j]:
                        concordantes += 0.5
    return concordantes / comparaveis

def riscos_de(idx):
    """Risco de cada paciente da lista idx, sem treinar."""
    riscos = []
    with torch.no_grad():
        for i in idx:
            riscos.append(prever(Z[i])[0].item())
    return np.array(riscos)


# -----------------------------------------------------------------------------
# Passo 5: treinar com descida do gradiente (Adam), todos os pacientes de
# treino em cada época. A cada época medimos o C-index na validação e
# guardamos os pesos da melhor época (paragem antecipada).
# -----------------------------------------------------------------------------
otimizador = torch.optim.Adam(parametros, lr=taxa, weight_decay=weight_decay)

hist_custo, hist_treino, hist_valid = [], [], []
melhor_c, melhor_epoca, melhores_pesos = -1, 0, None
for epoca in range(n_epocas):
    riscos = []
    for i in idx_treino:
        riscos.append(prever(Z[i])[0])
    riscos = torch.stack(riscos)              # junta os riscos num só vetor
    custo = custo_cox(riscos, tempo[idx_treino], evento[idx_treino])

    otimizador.zero_grad()
    custo.backward()          # backpropagation: calcula os gradientes
    otimizador.step()         # atualiza os pesos

    c_treino = c_index(tempo[idx_treino], evento[idx_treino], riscos.detach().numpy())
    c_valid = c_index(tempo[idx_valid], evento[idx_valid], riscos_de(idx_valid))
    hist_custo.append(custo.item())
    hist_treino.append(c_treino)
    hist_valid.append(c_valid)

    if c_valid > melhor_c:
        melhor_c, melhor_epoca = c_valid, epoca
        melhores_pesos = []
        for p in parametros:
            melhores_pesos.append(p.detach().clone())   # cópia dos pesos desta época
    if epoca % 20 == 0:
        print(f"época {epoca:3d}  custo = {custo.item():.3f}  C-index treino = {c_treino:.3f}  validação = {c_valid:.3f}")

# voltar aos pesos da melhor época na validação
with torch.no_grad():
    for k in range(len(parametros)):
        parametros[k].copy_(melhores_pesos[k])
print("Melhor época na validação:", melhor_epoca, "| C-index validação:", round(melhor_c, 3),
      "| C-index treino:", round(hist_treino[melhor_epoca], 3))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist_custo)
ax[0].set_xlabel("Época")
ax[0].set_ylabel("Custo do Cox (treino)")
ax[1].plot(hist_treino, label="Treino")
ax[1].plot(hist_valid, label="Validação")
ax[1].axvline(melhor_epoca, color="gray", linestyle="--", label="Melhor época")
ax[1].set_xlabel("Época")
ax[1].set_ylabel("C-index")
ax[1].legend()
plt.tight_layout()
plt.savefig("resultados/figuras/5_treino_atencao.png", dpi=150)
plt.close()


# -----------------------------------------------------------------------------
# Passo 6: avaliar no teste (uma única vez)
# Com poucas recorrências no teste, o valor muda muito com o sorteio:
# ainda NÃO é uma conclusão sobre qual modelo é melhor.
# -----------------------------------------------------------------------------
risco_teste = riscos_de(idx_teste)
print("C-index da atenção no teste:", round(c_index(tempo[idx_teste], evento[idx_teste], risco_teste), 3),
      "(comparar com o Cox do passo 3)")


# -----------------------------------------------------------------------------
# Passo 7: os pesos de atenção como mapa de influência
# Os recortes com mais atenção são os que mais contam para o score.
# Teste igual ao do passo 4: removemos as 5 regiões (50 recortes vizinhos
# cada, sem sobreposição) com mais atenção e comparamos a MUDANÇA do score
# (em valor absoluto) com a remoção de regiões aleatórias do mesmo tamanho.
# Ao remover recortes, a softmax volta a distribuir os pesos pelos que sobram.
# -----------------------------------------------------------------------------
tamanho_grupo, n_regioes, n_aleatorias = 50, 5, 100

linhas = []
for k in range(len(idx_teste)):
    i = idx_teste[k]
    with torch.no_grad():
        score_original, a = prever(Z[i])
    score_original, a = score_original.item(), a.numpy()
    coords = coordenadas[i]
    n = len(coords)

    # regiões: os 50 recortes mais próximos de cada recorte
    vizinhos = np.zeros((n, tamanho_grupo), dtype=int)
    for c in range(n):
        distancias = np.sqrt(((coords - coords[c]) ** 2).sum(axis=1))   # distância de cada recorte ao recorte c
        vizinhos[c] = np.argsort(distancias)[:tamanho_grupo]           # os 50 mais próximos
    atencao_regiao = a[vizinhos].sum(axis=1)       # atenção total de cada região

    mudancas = []
    for r in range(1 + n_aleatorias):
        ordem = np.argsort(-atencao_regiao) if r == 0 else rng.permutation(n)
        removidos = np.zeros(n, dtype=bool)
        regioes = 0
        for c in ordem:
            if removidos[vizinhos[c]].any():       # evita regiões sobrepostas
                continue
            removidos[vizinhos[c]] = True
            regioes += 1
            if regioes == n_regioes:
                break
        with torch.no_grad():
            novo = prever(Z[i][torch.tensor(~removidos)])[0].item()
        mudancas.append(abs(novo - score_original))
    mudancas = np.array(mudancas)
    linhas.append([casos[i], mudancas[0], mudancas[1:].mean(), np.percentile(mudancas[1:], 95)])

    # mapa de atenção do primeiro paciente de teste, como exemplo
    if k == 0:
        plt.figure(figsize=(7, 6))
        plt.scatter(coords[:, 0], coords[:, 1], c=a, cmap="viridis", s=12)
        plt.colorbar(label="Peso de atenção")
        plt.gca().invert_yaxis()
        plt.gca().set_aspect("equal")
        plt.title(f"{casos[i]}: atenção de cada recorte")
        plt.savefig(f"resultados/figuras/5_mapa_atencao_{casos[i]}.png", dpi=150)
        plt.close()

ablacao = pd.DataFrame(linhas, columns=["case_id", "mudanca_mais_atencao",
                                        "mudanca_aleatoria_media", "mudanca_aleatoria_p95"])
ablacao.to_csv("resultados/ablacao_atencao_teste.csv", index=False)

plt.figure(figsize=(6, 6))
plt.scatter(ablacao["mudanca_aleatoria_p95"], ablacao["mudanca_mais_atencao"], s=15)
maximo = ablacao[["mudanca_aleatoria_p95", "mudanca_mais_atencao"]].values.max()
plt.plot([0, maximo], [0, maximo], "k--", label="y = x")
plt.xlabel("Mudança com remoções aleatórias (percentil 95)")
plt.ylabel("Mudança com as regiões de mais atenção")
plt.title("Remoção de 250 recortes, um ponto por paciente de teste")
plt.legend()
plt.savefig("resultados/figuras/5_atencao_vs_aleatorias.png", dpi=150)
plt.close()

print("Pacientes acima do percentil 95 das aleatórias:",
      (ablacao["mudanca_mais_atencao"] > ablacao["mudanca_aleatoria_p95"]).sum(), "de", len(ablacao))
print("Figuras em resultados/figuras/")

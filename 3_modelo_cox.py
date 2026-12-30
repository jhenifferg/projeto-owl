# =============================================================================
# OWL - Passo 3: modelos de risco de recorrência (Cox)
#
# X tem um paciente por linha e 768 características (médias do Phikon).
# Para cada paciente temos o tempo t (follow_up_years) e o evento e (event).
#
# O script tem duas partes:
#   A. Comparar 3 modelos com validação cruzada repetida (resultado principal):
#      Cox ridge, Cox elastic net e PCA (10 componentes) + Cox.
#   B. Treinar o modelo final (Cox ridge) numa divisão treino/teste, que é
#      usado nas curvas de sobrevivência, na comparação com a regressão
#      logística e pelos scripts 4 e 5.
#
# Matéria das aulas usada aqui:
#   - padronização só com o treino (HW1)
#   - ridge e lasso, escolha de lambda (aula de regressão linear)
#   - validação cruzada e sobreajuste
#   - máxima verosimilhança (é assim que o Cox é ajustado)
#   - regressão logística, accuracy, matriz de confusão
#   - a PCA não está nos slides: é explicada no passo 3
#
# Correr com:  python 3_modelo_cox.py      (cerca de 10 minutos)
# =============================================================================

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.util import Surv

warnings.filterwarnings("ignore")   # avisos de convergência da biblioteca


# -----------------------------------------------------------------------------
# Passo 1: carregar os dados criados no passo 2
# Temos 768 características e poucas recorrências. Como na aula de regressão
# linear com mais parâmetros do que dados, X^T X deixa de ser invertível e o
# modelo "decora" o treino. Por isso precisamos de regularização.
# -----------------------------------------------------------------------------
pacientes = pd.read_csv("resultados/pacientes.csv")
casos = pacientes["case_id"].to_numpy(dtype=str)
X = pacientes.filter(like="phikon_").values
tempo = pacientes["follow_up_years"].values
evento = pacientes["event"].values

print("X:", X.shape)
print("Recorrências:", evento.sum(), "| Censurados:", (evento == 0).sum())


# -----------------------------------------------------------------------------
# Passo 2: como medir se o modelo acerta - o C-index
# O modelo dá a cada paciente um score de risco (maior = mais risco).
# Não queremos prever o tempo exato, queremos ORDENAR bem os pacientes.
#   - par (i, j) comparável: i teve recorrência e j ainda estava em
#     seguimento sem recorrência nessa altura (t_j > t_i);
#   - par concordante: o modelo deu mais risco a i do que a j.
#   C-index = (concordantes + 0,5 x empates) / comparáveis
# C-index = 1 ordena tudo bem; 0,5 é igual a atirar uma moeda ao ar.
# -----------------------------------------------------------------------------
def c_index(tempo, evento, risco):
    concordantes = 0.0
    comparaveis = 0
    for i in range(len(tempo)):
        if evento[i] == 1:
            for j in range(len(tempo)):
                if tempo[j] > tempo[i]:          # j ainda não tinha recorrência
                    comparaveis += 1
                    if risco[i] > risco[j]:
                        concordantes += 1
                    elif risco[i] == risco[j]:
                        concordantes += 0.5
    return concordantes / comparaveis

# Exemplo pequeno: A(2 anos, recorrência, 0,9) B(5, recorrência, 0,4)
# C(3, censurado, 0,5) D(8, censurado, 0,1). Pares comparáveis: A-B, A-C,
# A-D e B-D; todos bem ordenados -> C-index = 1.
print("C-index do exemplo:", c_index(np.array([2, 5, 3, 8]), np.array([1, 1, 0, 0]), np.array([0.9, 0.4, 0.5, 0.1])))


# -----------------------------------------------------------------------------
# Passo 3: o modelo de Cox e os 3 modelos que comparamos
#   h(t | x) = h0(t) * exp(theta^T x)
#   - h0(t) é um risco de base, igual para todos;
#   - o score de risco é theta^T x: uma combinação linear das características,
#     tal como na regressão linear.
# Os pesos theta são escolhidos por máxima verosimilhança, com uma
# penalização (como na aula de regressão linear):
#
#   Cox ridge        lambda * ||theta||^2: encolhe todos os pesos, mas nenhum
#                    fica exatamente a zero.
#   Cox elastic net  metade ridge, metade lasso (lambda * soma |theta_j|).
#                    A parte lasso põe muitos pesos exatamente a zero: o
#                    modelo fica a usar só algumas das 768 características.
#   PCA (10) + Cox   primeiro resumimos as 768 características em 10 números.
#                    A PCA (análise em componentes principais) procura as 10
#                    direções em que os pacientes mais variam e projeta cada
#                    paciente nessas direções. Depois o Cox (elastic net) usa
#                    só esses 10. Menos parâmetros = menos risco de decorar.
#
# Usamos CoxnetSurvivalAnalysis, que aceita as três penalizações:
#   alphas = [lambda]  força da penalização
#   l1_ratio           0 = ridge (a biblioteca não aceita 0, por isso usamos
#                      0,000001), 1 = lasso, 0,5 = elastic net.
# O Cox usa TODOS os pacientes, incluindo os censurados.
# -----------------------------------------------------------------------------
modelos = {
    #  nome:              (l1_ratio, usa PCA?, lambdas a experimentar, do mais forte para o mais fraco)
    "Cox ridge":          (1e-6, False, [10000, 1000, 100, 10, 1]),
    "Cox elastic net":    (0.5,  False, list(np.logspace(1, -2, 10))),
    "PCA (10) + Cox":     (0.5,  True,  list(np.logspace(1, -2, 10))),
}

def treinar(nome, lam, X_tr, t_tr, e_tr):
    """Padroniza com o treino, aplica a PCA (se for o caso) e ajusta o Cox.
    Devolve None se o ajuste não convergir com este lambda."""
    l1_ratio, usa_pca, _ = modelos[nome]
    media = X_tr.mean(axis=0)
    desvio = X_tr.std(axis=0)
    Z = (X_tr - media) / desvio              # padronização (HW1), só com o treino
    pca = None
    if usa_pca:
        pca = PCA(n_components=10).fit(Z)      # a PCA também só vê o treino
        Z = pca.transform(Z)
    try:
        cox = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alphas=[lam], max_iter=100000)
        cox.fit(Z, Surv.from_arrays(e_tr == 1, t_tr))
    except ArithmeticError:                  # com lambda pequeno o ajuste pode falhar
        return None
    return {"media": media, "desvio": desvio, "pca": pca, "cox": cox}

def prever(modelo, X_novo):
    """Score de risco de novos pacientes, com a média e o desvio do treino."""
    Z = (X_novo - modelo["media"]) / modelo["desvio"]
    if modelo["pca"] is not None:
        Z = modelo["pca"].transform(Z)
    return modelo["cox"].predict(Z)


# -----------------------------------------------------------------------------
# Passo 4: escolher lambda por validação cruzada (só com o treino)
# Dividimos o treino em 3 partes: para cada lambda treinamos em 2 e medimos
# o C-index na terceira, 3 vezes. Ficamos com o lambda de maior C-index médio.
# Guardamos também o C-index nas partes de treino, para ver o sobreajuste.
# -----------------------------------------------------------------------------
def escolher_lambda(nome, X_tr, t_tr, e_tr, semente=42):
    lambdas = modelos[nome][2]
    interna = StratifiedKFold(n_splits=3, shuffle=True, random_state=semente)
    c_treino, c_valid = [], []
    for lam in lambdas:
        notas_treino, notas_valid = [], []
        for a, b in interna.split(X_tr, e_tr):
            m = treinar(nome, lam, X_tr[a], t_tr[a], e_tr[a])
            if m is not None:
                notas_treino.append(c_index(t_tr[a], e_tr[a], prever(m, X_tr[a])))
                notas_valid.append(c_index(t_tr[b], e_tr[b], prever(m, X_tr[b])))
        # só conta se o ajuste funcionou nas 3 partes
        c_treino.append(np.mean(notas_treino) if len(notas_valid) == 3 else np.nan)
        c_valid.append(np.mean(notas_valid) if len(notas_valid) == 3 else -1)
    return lambdas[int(np.argmax(c_valid))], c_treino, c_valid


# =============================================================================
# PARTE A: comparar os 3 modelos com validação cruzada repetida
# =============================================================================

# -----------------------------------------------------------------------------
# Passo 5: validação cruzada repetida (o mesmo protocolo do checkpoint)
#   - 5 partições: cada paciente fica no teste exatamente uma vez;
#   - em cada partição, lambda é escolhido SÓ com o treino (passo 4);
#   - repetimos tudo 5 vezes com sorteios diferentes e fazemos a média.
# Todos os modelos usam as mesmas partições, para a comparação ser justa.
# É mais fiável do que uma só divisão quando há poucas recorrências.
# -----------------------------------------------------------------------------
n_repeticoes = 5
linhas = []
for rep in range(n_repeticoes):
    externa = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + rep)
    for parte, (tr, te) in enumerate(externa.split(X, evento)):
        for nome in modelos:
            lam = escolher_lambda(nome, X[tr], tempo[tr], evento[tr], semente=42 + rep)[0]
            m = treinar(nome, lam, X[tr], tempo[tr], evento[tr])
            linhas.append([rep + 1, parte + 1, nome, lam, c_index(tempo[te], evento[te], prever(m, X[te]))])
    print(f"Validação cruzada: repetição {rep + 1} de {n_repeticoes} feita")

comparacao = pd.DataFrame(linhas, columns=["repeticao", "particao", "modelo", "lambda", "c_index"])
comparacao.to_csv("resultados/comparacao_modelos.csv", index=False)

print("\nC-index no teste (média e desvio-padrão das 25 partições):")
print(comparacao.groupby("modelo")["c_index"].agg(["mean", "std", "min", "max"]).round(3))

nomes = list(modelos)
plt.figure(figsize=(8, 4))
valores = []
for n in nomes:
    valores.append(comparacao.loc[comparacao["modelo"] == n, "c_index"])
plt.boxplot(valores)
plt.xticks(range(1, len(nomes) + 1), nomes)
plt.axhline(0.5, color="gray", linestyle="--", label="Acaso")
plt.ylabel("C-index no teste (cada partição)")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/figuras/3_comparacao_modelos.png", dpi=150)
plt.close()


# =============================================================================
# PARTE B: modelo final (Cox ridge) numa divisão treino / teste
# =============================================================================

# -----------------------------------------------------------------------------
# Passo 6: divisão treino / teste e escolha de lambda
# 20 % dos pacientes ficam para teste, com a mesma proporção de recorrências
# (stratify). O teste só é usado UMA vez. Os scripts 4 e 5 usam esta mesma
# divisão.
# O gráfico mostra o SOBREAJUSTE: com lambda pequeno o modelo acerta quase
# tudo no treino e falha na validação.
# -----------------------------------------------------------------------------
X_treino, X_teste, t_treino, t_teste, e_treino, e_teste, casos_treino, casos_teste = train_test_split(
    X, tempo, evento, casos, test_size=0.2, stratify=evento, random_state=42)
print("\nTreino:", X_treino.shape, "com", e_treino.sum(), "recorrências")
print("Teste: ", X_teste.shape, "com", e_teste.sum(), "recorrências")

lam_cox, c_treino, c_valid = escolher_lambda("Cox ridge", X_treino, t_treino, e_treino)
lambdas = modelos["Cox ridge"][2]
for k in range(len(lambdas)):
    print(f"lambda = {lambdas[k]:<6} C-index treino = {c_treino[k]:.3f}   validação = {c_valid[k]:.3f}")
print("lambda escolhido:", lam_cox, "(se ficar num extremo da grelha, a grelha deve ser alargada)")

plt.semilogx(lambdas, c_treino, "o-", label="Treino")
plt.semilogx(lambdas, c_valid, "o-", label="Validação")
plt.axhline(0.5, color="gray", linestyle="--", label="Acaso")
plt.xlabel("λ (força da regularização)")
plt.ylabel("C-index médio (3 partições)")
plt.legend()
plt.savefig("resultados/figuras/3_validacao_cruzada.png", dpi=150)
plt.close()


# -----------------------------------------------------------------------------
# Passo 7: treinar com todo o treino e avaliar no teste (uma única vez)
# Guardamos o modelo de forma simples (média, desvio e pesos) para os
# scripts 4 e 5: o score de um paciente é theta^T z, com z padronizado.
# -----------------------------------------------------------------------------
final = treinar("Cox ridge", lam_cox, X_treino, t_treino, e_treino)
risco_treino = prever(final, X_treino)
risco_teste = prever(final, X_teste)
print("C-index do Cox ridge no treino:", round(c_index(t_treino, e_treino, risco_treino), 3))
print("C-index do Cox ridge no teste:", round(c_index(t_teste, e_teste, risco_teste), 3),
      f"(só {e_teste.sum()} recorrências no teste: muda muito com o sorteio)")

pesos = final["cox"].coef_[:, 0]
Z_teste = (X_teste - final["media"]) / final["desvio"]
assert np.allclose(Z_teste @ pesos, risco_teste)      # o score "à mão" é igual ao da biblioteca
np.savez("resultados/modelo_cox.npz", media=final["media"], desvio=final["desvio"], pesos=pesos,
         lam=lam_cox, casos_teste=casos_teste)


# -----------------------------------------------------------------------------
# Passo 8: comparação com a regressão logística a 5 anos
# A regressão logística das aulas precisa de uma resposta sim/não:
#   y = 1  recorrência até aos 5 anos
#   y = 0  seguido mais de 5 anos sem recorrência
#   sem rótulo: censurado antes dos 5 anos -> fica de fora (não sabemos o
#   que lhe aconteceria). É esta perda de pacientes que o Cox evita.
# Usamos a mesma padronização do treino e C = 1 / lambda, sem afinar.
# -----------------------------------------------------------------------------
Z_treino = (X_treino - final["media"]) / final["desvio"]
y5_treino = ((e_treino == 1) & (t_treino <= 5)).astype(int)
y5_teste = ((e_teste == 1) & (t_teste <= 5)).astype(int)
com_rotulo_treino = (y5_treino == 1) | (t_treino > 5)
com_rotulo_teste = (y5_teste == 1) | (t_teste > 5)
print("Logística - treino com rótulo:", com_rotulo_treino.sum(), "de", len(y5_treino),
      "| teste com rótulo:", com_rotulo_teste.sum(), "de", len(y5_teste))

logistica = LogisticRegression(C=1 / lam_cox, max_iter=5000)
logistica.fit(Z_treino[com_rotulo_treino], y5_treino[com_rotulo_treino])

# a probabilidade serve de score de risco, para usar o mesmo C-index
prob_teste = logistica.predict_proba(Z_teste)[:, 1]
print("C-index da logística no teste:", round(c_index(t_teste, e_teste, prob_teste), 3))

# Como classificador: accuracy e matriz de confusão nos pacientes com rótulo.
# Há muito mais "não" do que "sim", por isso dizer sempre "não" já dá
# accuracy alta: a accuracy sozinha engana.
previsto = logistica.predict(Z_teste[com_rotulo_teste])
print("Accuracy da logística:         ", round(accuracy_score(y5_teste[com_rotulo_teste], previsto), 3))
print("Accuracy de dizer sempre 'não':", round(np.mean(y5_teste[com_rotulo_teste] == 0), 3))
ConfusionMatrixDisplay.from_predictions(y5_teste[com_rotulo_teste], previsto,
                                        display_labels=["Sem recorrência", "Recorrência ≤ 5 anos"])
plt.savefig("resultados/figuras/3_matriz_confusao.png", dpi=150)
plt.close()


# -----------------------------------------------------------------------------
# Passo 9: categorias de risco e curvas de sobrevivência
# A proposta pede categorias de risco e estimativas temporais:
#   - limiar = mediana do score no treino;
#   - pacientes de teste acima do limiar = alto risco; os outros = baixo risco;
#   - para cada grupo, a curva de Kaplan-Meier: fração de pacientes ainda sem
#     recorrência ao longo do tempo (os censurados contam enquanto estão em
#     seguimento e saem da conta quando são censurados).
# -----------------------------------------------------------------------------
limiar = np.median(risco_treino)
alto = risco_teste > limiar

for grupo, nome in [(~alto, "Baixo risco"), (alto, "Alto risco")]:
    t, s = kaplan_meier_estimator(e_teste[grupo] == 1, t_teste[grupo])
    plt.step(t, s, where="post", label=f"{nome} (n = {grupo.sum()}, recorrências = {e_teste[grupo].sum()})")
    for ano in [3, 5]:
        print(f"{nome}: fração sem recorrência aos {ano} anos = {s[t <= ano][-1]:.2f}")

plt.ylim(0, 1.05)
plt.xlabel("Anos após a cirurgia")
plt.ylabel("Fração sem recorrência")
plt.title("Pacientes de teste")
plt.legend()
plt.savefig("resultados/figuras/3_kaplan_meier.png", dpi=150)
plt.close()

print("Figuras em resultados/figuras/")

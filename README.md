# Projeto OWL — Previsão da recorrência bioquímica do cancro da próstata

Catarina Marantes · Cláudia Reis · Jheniffer Guimarães — DACO, Mestrado em Bioengenharia (FEUP), 2026/27

O código está organizado em **4 notebooks**, que se correm por ordem.
Usam as mesmas bibliotecas das aulas (`numpy`, `pandas`, `matplotlib`, `scikit-learn`), mais `scikit-survival` para o modelo de Cox, e `openslide` + `transformers` para ler as lâminas e usar o Phikon.

| Notebook | O que faz | Matéria das aulas |
|---|---|---|
| `01_preparar_recortes.ipynb` | Lê uma lâmina, sorteia 1 000 recortes com tecido, filtra os de vidro e extrai 768 características por recorte com o Phikon. | Redes neuronais (rede pré-treinada como extratora de características) |
| `02_dados_por_paciente.ipynb` | Faz a média dos recortes válidos (uma linha por paciente) e junta o tempo e o evento. | — |
| `03_modelos.ipynb` | C-index, Cox ridge / elastic net / PCA + Cox, regressão logística a 5 anos como comparação, validação cruzada repetida, teste de permutação e curvas de Kaplan-Meier por grupo de risco. | Padronização, ridge/lasso, validação cruzada, sobreajuste, máxima verosimilhança, PCA, regressão logística |
| `04_mapas_influencia.ipynb` | Remove regiões de 50 recortes, mede a variação do score e compara a remoção das regiões mais influentes com remoções aleatórias, para todos os pacientes. | — |

Os 175 pacientes já processados estão em `resultados_piloto/`. Os notebooks 2, 3 e 4 correm só com esses ficheiros (cerca de 7 minutos no total). O notebook 1 só é preciso para um caso novo e precisa da lâmina em `imagens/` e da máscara em `mascaras/`.

## Instalar

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
jupyter notebook
```

## Pastas

- `resultados_piloto/<caso>/piloto_v1_1000/`: características Phikon (`caracteristicas.npz`), coordenadas e controlo de qualidade de cada lâmina.
- `dados/training_labels.csv`: tempo de seguimento e evento de cada paciente.
- `resultados/`: saídas dos notebooks (não vai para o GitHub).
- `visualizacoes/`, `resultados_a_apresentar/`: figuras e materiais do checkpoint.
- `antigo/`: os scripts da versão anterior, guardados só para referência.

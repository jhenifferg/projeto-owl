# Projeto OWL: previsão da recorrência bioquímica do cancro da próstata

Catarina Marantes · Cláudia Reis · Jheniffer Guimarães. DACO, Mestrado em Bioengenharia (FEUP), 2026/27.

Cada lâmina é dividida em 1 000 recortes de tecido, e o Phikon (rede neuronal pré-treinada, mantida fixa) dá 768 números por recorte. O paciente é representado pela média dos recortes (modelo de base, Cox com ridge) ou por uma média ponderada aprendida com atenção (Ilse et al., 2018). Medimos o C-index em pacientes de teste e vemos que regiões da lâmina mais mexem no score.

## Os scripts (correr por ordem, na raiz do projeto)

| Script | O que faz | Matéria das aulas |
|---|---|---|
| `1_preparar_recortes.py` | Para **uma** lâmina: verifica a lâmina e a máscara, sorteia 1 000 recortes no tecido, marca os de vidro, extrai 768 características por recorte com o Phikon e grava uma figura de verificação. | Redes neuronais (rede pré-treinada como extratora de características) |
| `2_dados_por_paciente.py` | Média dos recortes válidos (uma linha por paciente) e junta o tempo e o evento. | Médias, histogramas |
| `3_modelo_cox.py` | Primeiro compara 3 modelos (Cox ridge, Cox elastic net, PCA 10 + Cox) com validação cruzada repetida (5 partições × 5 repetições, λ escolhido só com o treino): é o resultado principal. Depois treina o modelo final (Cox ridge) numa divisão treino/teste, compara-o com a regressão logística a 5 anos e desenha as curvas de Kaplan-Meier por grupo de risco. | Ridge, lasso, validação cruzada, sobreajuste, máxima verosimilhança, regressão logística, accuracy, matriz de confusão (a PCA é explicada nos comentários) |
| `4_mapas_influencia.py` | Nos pacientes de teste: remove regiões de 50 recortes, mede a mudança do score (em valor absoluto, como no script 5), grava um mapa de influência por paciente e compara as regiões mais influentes com regiões aleatórias. | — |
| `5_atencao.py` | Em vez da média, uma pequena rede de **atenção** dá um peso a cada recorte (média ponderada) e treina o Cox por descida do gradiente (PyTorch). Usa a mesma divisão treino/teste do passo 3 e faz o mesmo teste de remoção com as regiões de mais atenção. | Redes neuronais (camada escondida, tanh, softmax, backpropagation), weight decay, validação e paragem antecipada |

Cada script tem comentários a explicar cada passo. Os passos 2 a 5 correm só com o que já está em `resultados_piloto/`. O passo 3 é o mais demorado (cerca de 10 minutos), os outros levam 1 a 2 minutos cada:

```bash
python 2_dados_por_paciente.py
python 3_modelo_cox.py
python 4_mapas_influencia.py
python 5_atencao.py
```

As tabelas ficam em `resultados/`, as figuras em `resultados/figuras/` e os mapas de influência de cada paciente de teste em `resultados/figuras/mapas/`.

## Instalar

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Processar e subir uma lâmina nova

1. Pôr os ficheiros (não vão para o GitHub):
   ```text
   imagens/case_radboud_XXXX.tif
   mascaras/case_radboud_XXXX_tissue.tif
   dados/training_labels.csv
   ```
2. Escrever o caso no `config_local.json` (também fica fora do GitHub, para não haver conflitos entre colegas):
   ```json
   { "caso": "case_radboud_XXXX", "execucao": "piloto_v1_1000" }
   ```
3. Correr `python 1_preparar_recortes.py`. Grava em `resultados_piloto/<caso>/piloto_v1_1000/` os ficheiros `caracteristicas.npz`, `coordenadas.csv` e `qualidade_recortes.csv`, e as figuras `mapa_filtragem.png` (verde = mantido, vermelho = vidro) e `recortes_excluidos.png` em `visualizacoes/<caso>/piloto_v1_1000/`. Abrir o mapa e confirmar que os recortes estão no tecido. Se o caso já tiver `caracteristicas.npz`, o Phikon não é repetido: só se refazem as tabelas e as figuras.
4. Subir:
   ```bash
   git add resultados_piloto/case_radboud_XXXX visualizacoes/case_radboud_XXXX
   git commit -m "Adicionar lâmina XXXX"
   git pull --rebase
   git push
   ```
5. Para receber as lâminas das colegas: `git pull`. Depois voltar a correr os passos 2 a 5, sem mudar nada.

Os parâmetros dos recortes (1 000 recortes, 224 px, 0,5 µm/px, 80 % de tecido, semente 42, versão fixa do Phikon) estão no topo do script 1 e são iguais para toda a equipa. Não os mudem, senão os pacientes deixam de ser comparáveis.

## Pastas

- `resultados_piloto/<caso>/piloto_v1_1000/`: características, coordenadas e controlo de qualidade de cada lâmina.
- `dados/training_labels.csv`: tempo de seguimento e evento de cada paciente.
- `resultados/`: o que os scripts 2 a 5 gravam. Fica fora do GitHub e volta a ser criado ao correr os scripts.
- `visualizacoes/<caso>/piloto_v1_1000/`: figuras de verificação de cada lâmina (32 lâminas antigas só têm `distribuicao_recortes.png`).

## Estado (dezembro de 2026)

- 207 lâminas processadas, com 33 recorrências observadas. A proposta previa pelo menos metade das 508.
- O teste da divisão final tem só 7 recorrências, por isso o C-index ainda varia muito. Os números atuais **não** são resultados finais e os parâmetros não foram afinados.

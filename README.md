# Projeto OWL: previsão da recorrência bioquímica do cancro da próstata

Catarina Marantes · Cláudia Reis · Jheniffer Guimarães. DACO, Mestrado em Bioengenharia (FEUP), 2026/27.

Cada lâmina é dividida em 1 000 recortes de tecido, e o Phikon (rede neuronal pré-treinada, mantida fixa) dá 768 números por recorte. O paciente é representado pela média dos recortes (modelo de base, Cox com ridge) ou por uma média ponderada aprendida com atenção (Ilse et al., 2018). Medimos o C-index em pacientes de teste e vemos que regiões da lâmina mais mexem no score.

## Os scripts (correr por ordem, na raiz do projeto)

| Script | O que faz |
|---|---|
| `1_preparar_recortes.py` | Para **uma** lâmina: verifica a lâmina e a máscara, sorteia 1 000 recortes no tecido, marca os de vidro, extrai 768 características por recorte com o Phikon e grava uma figura de verificação. |
| `2_dados_por_paciente.py` | Média dos recortes válidos (uma linha por paciente) e junta o tempo e o evento. |
| `3_modelo_cox.py` | Primeiro compara 3 modelos (Cox ridge, Cox elastic net, PCA 10 + Cox) com validação cruzada repetida (5 partições × 5 repetições, λ escolhido só com o treino): é o resultado principal. Depois treina o modelo final (Cox ridge) numa divisão treino/teste, compara-o com a regressão logística a 5 anos e desenha as curvas de Kaplan-Meier por grupo de risco. |
| `4_mapas_influencia.py` | Nos pacientes de teste: remove regiões de 50 recortes, mede a mudança do score (em valor absoluto, como no script 5), grava um mapa de influência por paciente e compara as regiões mais influentes com regiões aleatórias. |
| `5_atencao.py` | Em vez da média, uma pequena rede de **atenção** dá um peso a cada recorte (média ponderada) e treina o Cox por descida do gradiente (PyTorch). Usa a mesma divisão treino/teste do passo 3 e faz o mesmo teste de remoção com as regiões de mais atenção. |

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

## Como cada lâmina foi processada

O passo 1 é feito lâmina a lâmina. Para reproduzir uma lâmina:

1. Descarregar a lâmina e a máscara de tecido do conjunto LEOPARD para estas pastas (são ficheiros grandes e não estão no repositório; os rótulos já estão em `dados/training_labels.csv`):
   ```text
   imagens/case_radboud_XXXX.tif
   mascaras/case_radboud_XXXX_tissue.tif
   ```
2. Indicar o caso no ficheiro `config_local.json`:
   ```json
   { "caso": "case_radboud_XXXX", "execucao": "piloto_v1_1000" }
   ```
3. Correr `python 1_preparar_recortes.py`. O script grava em `resultados_piloto/<caso>/piloto_v1_1000/` os ficheiros `caracteristicas.npz`, `coordenadas.csv` e `qualidade_recortes.csv`, e em `visualizacoes/<caso>/piloto_v1_1000/` as figuras `mapa_filtragem.png` (verde = recorte mantido, vermelho = vidro) e `recortes_excluidos.png`. O mapa serve para confirmar visualmente que os recortes estão no tecido. Se o caso já tiver `caracteristicas.npz`, o Phikon não é corrido outra vez e só se refazem as tabelas e as figuras.

Todas as lâminas foram processadas com os mesmos parâmetros, para que os pacientes sejam comparáveis: 1 000 recortes por lâmina, de 224 × 224 píxeis a 0,5 µm por píxel, com pelo menos 80 % de tecido, sorteio com semente fixa (42) e a mesma versão do Phikon. Estes valores estão definidos no início do script 1.

## Pastas

- `resultados_piloto/<caso>/piloto_v1_1000/`: características, coordenadas e controlo de qualidade de cada lâmina.
- `dados/training_labels.csv`: tempo de seguimento e evento de cada paciente.
- `resultados/`: as tabelas e figuras que os scripts 2 a 5 gravam (a tabela `pacientes.csv` fica fora do GitHub e volta a ser criada pelo script 2).
- `visualizacoes/<caso>/piloto_v1_1000/`: figuras de verificação de cada lâmina (32 lâminas antigas só têm `distribuicao_recortes.png`).

## Estado (dezembro de 2026)

- 255 lâminas processadas (conjunto final), com 65 recorrências observadas. A proposta previa pelo menos metade das 508.
- O teste da divisão final tem só 13 recorrências, por isso o C-index ainda varia muito. Os números atuais **não** são resultados finais e os parâmetros não foram afinados.

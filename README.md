# OWL: previsão da recorrência bioquímica do cancro da próstata a partir de lâminas inteiras

**Autoras:** Catarina Marantes (up202602687), Cláudia Reis (up202609579) e Jheniffer Guimarães (up202511696)

**Unidade curricular:** Diagnóstico Assistido por Computador (DACO), Mestrado em Bioengenharia, FEUP, 2026/27

## Objetivo

Este projeto prevê o risco de recorrência bioquímica após prostatectomia radical a partir de lâminas histológicas digitalizadas e avalia se as explicações espaciais dos modelos são fiéis ao seu comportamento. A questão central é a seguinte: remover as regiões que o modelo considera mais influentes altera a previsão mais do que remover regiões aleatórias do mesmo tamanho?

## Dados

Usou-se o conjunto público de treino do desafio [LEOPARD](https://leopard.grand-challenge.org/), com 508 pacientes e uma lâmina por paciente. Foram processados 255 pacientes, dos quais 65 tiveram recorrência observada. Os restantes 190 são censurados, ou seja, não tiveram recorrência até ao fim do seguimento.

As lâminas e as máscaras de tecido não estão incluídas, devido ao seu tamanho. As características já extraídas das 255 lâminas (pasta `resultados_piloto/`) e as figuras de verificação (pasta `visualizacoes/`) estão disponíveis no repositório https://github.com/jhenifferg/projeto-owl, mas não no ficheiro zip entregue, também devido ao tamanho. Para reproduzir os resultados com os scripts 2 a 5, é necessário descarregar a pasta `resultados_piloto/`, sem precisar de qualquer imagem.

## Método

De cada lâmina sorteiam-se 1 000 recortes de tecido. Cada recorte é descrito por 768 características extraídas com o Phikon, uma rede neuronal pré-treinada em histologia e usada sem ajuste dos pesos. Os recortes compostos quase só por vidro são excluídos.

As características dos recortes são depois agregadas num único vetor por paciente, de duas formas. Na primeira, calcula-se a média dos recortes e ajustam-se modelos de Cox regularizados. Na segunda, uma pequena rede de atenção (Ilse et al., 2018) aprende o peso de cada recorte e o modelo de Cox é treinado sobre a média ponderada.

O desempenho é medido com o C-index, em pacientes não usados no treino. A fidelidade das explicações é avaliada nos pacientes de teste, removendo até 5 regiões de 50 recortes vizinhos e comparando a alteração do score com a de 100 remoções aleatórias.

## Instalação

É necessário Python 3. Na pasta principal do projeto, em macOS ou Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Em Windows, a segunda linha é substituída por `.venv\Scripts\activate`.

## Reproduzir os resultados

Os scripts devem ser corridos na pasta principal do projeto e por esta ordem:

```bash
python 2_dados_por_paciente.py
python 3_modelo_cox.py
python 4_mapas_influencia.py
python 5_atencao.py
```

O script 3 é o mais demorado, com cerca de 10 minutos. As tabelas são gravadas em `resultados/` e as figuras em `resultados/figuras/`. Os restantes valores são apresentados no terminal.

O script 1 não é necessário para reproduzir os resultados, porque só serve para processar uma lâmina a partir da imagem original.

## Descrição dos scripts

### 1. Preparação dos recortes (`1_preparar_recortes.py`)

Processa uma lâmina de cada vez. Sorteia os recortes dentro do tecido, assinala os que são quase só vidro, extrai as características com o Phikon e grava as figuras de verificação.

### 2. Dados por paciente (`2_dados_por_paciente.py`)

Calcula a média dos recortes válidos de cada paciente e junta-lhe o tempo de seguimento e o indicador de recorrência. Cria a tabela `resultados/pacientes.csv`, usada pelos scripts 3 e 5.

### 3. Modelos de Cox (`3_modelo_cox.py`)

Compara três modelos (Cox ridge, Cox elastic net e PCA com 10 componentes seguida de Cox) por validação cruzada repetida, com 5 partições e 5 repetições. A regularização é escolhida apenas com os dados de treino.

Em seguida, treina o Cox ridge numa divisão única, com 80% dos pacientes para treino e 20% para teste. Compara-o com uma regressão logística a 5 anos e desenha as curvas de Kaplan-Meier por grupo de risco.

### 4. Mapas de influência (`4_mapas_influencia.py`)

Mede a alteração do score do Cox ridge quando se remove cada região da lâmina. Grava um mapa de influência por paciente de teste, em `resultados/figuras/mapas/`, e compara a remoção das regiões que mais aumentam o risco previsto com remoções aleatórias.

### 5. Modelo de atenção (`5_atencao.py`)

Treina o modelo de atenção em PyTorch, com a mesma divisão entre treino e teste do script 3, e aplica o mesmo teste de remoção às regiões com mais atenção.

## Resultados principais

Na validação cruzada repetida, o C-index médio foi de 0,654 no Cox elastic net, 0,635 no Cox ridge e 0,615 na PCA seguida de Cox. As diferenças entre modelos são pequenas face à variação entre partições.

Na divisão única, o C-index no teste foi de 0,612 no Cox ridge e de 0,712 no modelo de atenção. Como o teste tem 51 pacientes e apenas 13 recorrências, esta diferença não é conclusiva.

Quanto à fidelidade das explicações, a remoção das regiões mais influentes do Cox ridge alterou o score mais do que o percentil 95 das remoções aleatórias em todos os 51 pacientes de teste. Com as regiões de maior atenção, isso aconteceu em 30 dos 51.

## Processar uma lâmina de raiz

Este passo é opcional e exige as imagens originais.

1. Descarregar do conjunto LEOPARD a lâmina e a respetiva máscara de tecido e guardá-las como `imagens/case_radboud_XXXX.tif` e `mascaras/case_radboud_XXXX_tissue.tif`.

2. Criar na pasta principal o ficheiro `config_local.json`, com a identificação do caso:

   ```json
   { "caso": "case_radboud_XXXX", "execucao": "piloto_v1_1000" }
   ```

3. Correr `python 1_preparar_recortes.py`.

Se o caso já tiver características gravadas, o script não volta a correr o Phikon e refaz apenas as tabelas e as figuras de verificação.

Todas as lâminas foram processadas com os mesmos parâmetros, definidos no início do script: 1 000 recortes de 224 × 224 píxeis, a 0,5 µm por píxel, com pelo menos 80% de tecido, sorteio com semente fixa (42) e a mesma versão do Phikon.

## Organização das pastas

**`dados/`** contém o ficheiro `training_labels.csv`, com o tempo de seguimento e o indicador de recorrência de cada paciente.

**`resultados_piloto/`** contém, para cada lâmina, as características, as coordenadas e o controlo de qualidade dos recortes. É a entrada dos scripts 2, 4 e 5.

**`visualizacoes/`** contém as figuras de verificação de cada lâmina. Na maioria dos casos, o ficheiro `mapa_filtragem.png` mostra a verde os recortes mantidos e a vermelho os excluídos. As 32 lâminas processadas no início do projeto têm apenas a figura `distribuicao_recortes.png`.

**`resultados/`** contém as tabelas, o modelo final e as figuras produzidas pelos scripts 2 a 5.

## Referência

M. Ilse, J. Tomczak e M. Welling, "Attention-based Deep Multiple Instance Learning", Proceedings of the 35th International Conference on Machine Learning, PMLR 80, 2018.

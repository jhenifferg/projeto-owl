# =============================================================================
# OWL - Passo 1: preparar os recortes de UMA lâmina
#
# Transforma uma lâmina (imagem gigante) numa tabela de números:
#   1. abre a lâmina e a máscara de tecido (OpenSlide);
#   2. sorteia 1 000 recortes de 224 x 224 píxeis dentro do tecido;
#   3. marca os recortes que são quase só vidro (controlo de qualidade);
#   4. passa cada recorte pelo Phikon (rede neuronal já treinada em histologia)
#      e fica com 768 números por recorte;
#   5. grava tudo em resultados_piloto/<caso>/piloto_v1_1000/ e as 2 figuras
#      de verificação em visualizacoes/<caso>/piloto_v1_1000/.
#
# Se o caso já tiver as características (caracteristicas.npz), o Phikon NÃO é
# repetido: o script só refaz a tabela de qualidade e as figuras.
#
# Matéria das aulas: redes neuronais. Não treinamos o Phikon; usamos as suas
# camadas escondidas como extratora de características (como na aula, as
# camadas escondidas aprendem representações úteis dos dados).
#
# Antes de correr: pôr a lâmina em imagens/<caso>.tif, a máscara em
# mascaras/<caso>_tissue.tif e escrever o caso no config_local.json.
# Correr com:  python 1_preparar_recortes.py
# =============================================================================

import json
import os
import numpy as np
import pandas as pd
import openslide
from PIL import Image, ImageDraw
import torch
from transformers import AutoImageProcessor, ViTModel


# -----------------------------------------------------------------------------
# Parâmetros comuns: IGUAIS para toda a equipa, para que os vetores de
# pacientes diferentes possam ser comparados. Não alterar.
# -----------------------------------------------------------------------------
n_recortes = 1000        # recortes por lâmina
tamanho = 224            # tamanho de entrada do Phikon (píxeis)
mpp_alvo = 0.5           # micrómetros por píxel: cada recorte cobre ~112 x 112 µm
minimo_tecido = 0.80     # fração mínima de tecido na máscara
semente = 42             # o sorteio é sempre o mesmo
revisao_phikon = "057cc0295895c2df3dd7681a89680da6015cbefe"   # versão fixa dos pesos

# O caso de cada colega vem do config_local.json (não vai para o GitHub)
config = json.load(open("config_local.json"))
caso = config["caso"]
execucao = config.get("execucao", "piloto_v1_1000")

pasta_saida = f"resultados_piloto/{caso}/{execucao}"
pasta_figuras = f"visualizacoes/{caso}/{execucao}"
ja_tem_phikon = os.path.exists(f"{pasta_saida}/caracteristicas.npz")
if ja_tem_phikon:
    print("Este caso já tem características: o Phikon não vai ser repetido.")


# -----------------------------------------------------------------------------
# Passo 1: abrir a lâmina e a máscara
# Uma lâmina tem vários níveis (como um mapa com zoom); o nível 0 é a
# resolução máxima. O MPP diz quantos micrómetros mede cada píxel.
# -----------------------------------------------------------------------------
lamina = openslide.OpenSlide(f"imagens/{caso}.tif")
mascara = openslide.OpenSlide(f"mascaras/{caso}_tissue.tif")

print("Caso:", caso)
print("Níveis da lâmina: ", lamina.level_dimensions)
print("Níveis da máscara:", mascara.level_dimensions)

if openslide.PROPERTY_NAME_MPP_X not in lamina.properties:
    raise SystemExit("A lâmina não tem MPP. Registar o caso para revisão.")
mpp_x = float(lamina.properties[openslide.PROPERTY_NAME_MPP_X])
mpp_y = float(lamina.properties[openslide.PROPERTY_NAME_MPP_Y])
print("Micrómetros por píxel:", mpp_x, mpp_y)

# Para o recorte ficar a 0,5 µm/px depois de reduzido a 224 px, lemos uma
# região maior no nível 0:  lado = 224 x 0,5 / MPP
# (ex.: MPP = 0,2425 -> lemos 462 px e reduzimos para 224 px)
largura = round(tamanho * mpp_alvo / mpp_x)
altura = round(tamanho * mpp_alvo / mpp_y)
print("Região lida no nível 0:", largura, "x", altura, "px")


# -----------------------------------------------------------------------------
# Passo 2: escolher onde há tecido
# A máscara é uma imagem mais pequena em que o valor 1 significa tecido.
# Dividimos a lâmina numa grelha e, para cada quadrado, vemos que fração da
# máscara correspondente é tecido.
# -----------------------------------------------------------------------------
tecido = np.array(mascara.read_region((0, 0), 0, mascara.dimensions).convert("RGB"))[:, :, 0] == 1

# quantas vezes a lâmina é maior do que a máscara
escala_x = lamina.dimensions[0] / mascara.dimensions[0]
escala_y = lamina.dimensions[1] / mascara.dimensions[1]

candidatos = []
for y in range(0, lamina.dimensions[1] - altura + 1, altura):
    for x in range(0, lamina.dimensions[0] - largura + 1, largura):
        # a mesma região, em coordenadas da máscara
        m = tecido[int(np.floor(y / escala_y)):int(np.ceil((y + altura) / escala_y)),
                   int(np.floor(x / escala_x)):int(np.ceil((x + largura) / escala_x))]
        if m.mean() >= minimo_tecido:
            candidatos.append((x, y))

candidatos = np.array(candidatos)
print("Quadrados com tecido suficiente:", len(candidatos))

# Sorteamos 1 000 quadrados, sem repetição. A semente fixa torna o sorteio repetível.
rng = np.random.default_rng(semente)
escolhidos = rng.choice(len(candidatos), size=n_recortes, replace=False)
coordenadas = candidatos[escolhidos]


# -----------------------------------------------------------------------------
# Passo 3: ler os recortes e reduzi-los para 224 x 224
# -----------------------------------------------------------------------------
recortes = []
for x, y in coordenadas:
    regiao = lamina.read_region((int(x), int(y)), 0, (largura, altura)).convert("RGB")
    recortes.append(regiao.resize((tamanho, tamanho), Image.Resampling.LANCZOS))
print("Recortes lidos:", len(recortes))


# -----------------------------------------------------------------------------
# Passo 4: controlo de qualidade (recortes que são quase só vidro)
# A máscara não é perfeita: alguns recortes são vidro, bordas ou buracos.
# Para cada recorte medimos duas coisas simples:
#   - fração de tecido real: píxeis que NÃO são claros e sem cor
#     (no espaço HSV, saturação < 0,08 e brilho > 0,85 conta como fundo);
#   - textura: desvio-padrão do cinzento numa janela 7 x 7 à volta de cada
#     píxel (mediana). O vidro é liso; o tecido tem núcleos e fibras.
# Excluímos se tiver menos de 25 % de tecido real E textura abaixo de 3,5.
# (limiares calibrados pelo grupo com os casos 0661 e 0149)
# O recorte excluído não é apagado: fica marcado com excluir = 1.
# -----------------------------------------------------------------------------
fracao_tecido = np.zeros(n_recortes)
textura = np.zeros(n_recortes)
for i, img in enumerate(recortes):
    hsv = np.array(img.convert("HSV"), dtype=float) / 255
    fundo = (hsv[:, :, 1] < 0.08) & (hsv[:, :, 2] > 0.85)   # claro e sem cor = vidro
    fracao_tecido[i] = 1 - fundo.mean()

    cinzento = np.pad(np.array(img.convert("L"), dtype=float), 3, mode="reflect")
    janelas = np.lib.stride_tricks.sliding_window_view(cinzento, (7, 7))
    textura[i] = np.median(janelas.std(axis=(2, 3)))          # textura típica do recorte

excluir = (fracao_tecido < 0.25) & (textura < 3.5)
print("Recortes excluídos (vidro):", excluir.sum(), "de", n_recortes)


# -----------------------------------------------------------------------------
# Passo 5: extrair as características com o Phikon
# O Phikon é um Vision Transformer treinado por outra equipa em milhões de
# recortes de histologia. Ficamos com o vetor de 768 valores do token [CLS]
# (a primeira posição da última camada escondida).
# -----------------------------------------------------------------------------
if not ja_tem_phikon:
    dispositivo = "mps" if torch.backends.mps.is_available() else "cpu"   # GPU do Mac, se existir
    preparador = AutoImageProcessor.from_pretrained("owkin/phikon", revision=revisao_phikon)
    phikon = ViTModel.from_pretrained("owkin/phikon", revision=revisao_phikon, add_pooling_layer=False)
    phikon.to(dispositivo)
    phikon.eval()

    vetores = []
    with torch.no_grad():                       # não estamos a treinar, só a usar a rede
        for i, img in enumerate(recortes):
            entrada = preparador(images=img, return_tensors="pt").to(dispositivo)
            saida = phikon(**entrada)
            vetores.append(saida.last_hidden_state[0, 0, :].cpu().numpy())
            if (i + 1) % 100 == 0:
                print("Phikon:", i + 1, "de", n_recortes)

    caracteristicas = np.array(vetores, dtype=np.float32)

    # Verificação final: 1 000 linhas x 768 colunas, sem valores em falta
    print("Matriz de características:", caracteristicas.shape)
    assert caracteristicas.shape == (n_recortes, 768)
    assert np.isfinite(caracteristicas).all()


# -----------------------------------------------------------------------------
# Passo 6: guardar
# Tudo NA MESMA ORDEM: a linha i das características corresponde ao recorte i
# das coordenadas e da tabela de qualidade.
# -----------------------------------------------------------------------------
os.makedirs(pasta_saida, exist_ok=True)
nomes = []
for i in range(1, n_recortes + 1):
    nomes.append(f"recorte_{i:03d}.png")      # recorte_001.png, recorte_002.png, ...
nomes = np.array(nomes)

if not ja_tem_phikon:
    np.savez_compressed(f"{pasta_saida}/caracteristicas.npz",
                        caracteristicas=caracteristicas, coordenadas=coordenadas, ficheiros=nomes)
else:
    # confirmar que o sorteio deu os mesmos recortes que da primeira vez
    antigos = np.load(f"{pasta_saida}/caracteristicas.npz")
    assert (antigos["coordenadas"] == coordenadas).all(), "As coordenadas não coincidem com o lote guardado!"

pd.DataFrame({"ficheiro": nomes, "x": coordenadas[:, 0], "y": coordenadas[:, 1]}) \
    .to_csv(f"{pasta_saida}/coordenadas.csv", index=False)
pd.DataFrame({"ficheiro": nomes,
              "fracao_tecido_real": fracao_tecido.round(4),
              "textura_p50": textura.round(3),
              "excluir": excluir.astype(int)}) \
    .to_csv(f"{pasta_saida}/qualidade_recortes.csv", index=False)
print("Guardado em", pasta_saida)


# -----------------------------------------------------------------------------
# Passo 7: as 2 figuras de verificação
#   mapa_filtragem.png      recortes sobre a lâmina: verde = mantido,
#                           vermelho = excluído (vidro)
#   recortes_excluidos.png  miniaturas dos recortes excluídos
# Servem para confirmar visualmente que os recortes estão no tecido e que o
# filtro só tirou vidro. Se não, registar o caso para revisão.
# -----------------------------------------------------------------------------
os.makedirs(pasta_figuras, exist_ok=True)

# 7a. mapa: usamos o nível mais detalhado da lâmina com largura até 2500 px
nivel = 0
while lamina.level_dimensions[nivel][0] > 2500:    # descer de nível até a largura ser <= 2500
    nivel = nivel + 1
reducao = lamina.level_downsamples[nivel]
fundo = lamina.read_region((0, 0), nivel, lamina.level_dimensions[nivel]).convert("RGB")
desenho = ImageDraw.Draw(fundo)
lado = max(largura / reducao, 3)
for querer_excluidos in [False, True]:          # os vermelhos ficam por cima
    for i in range(n_recortes):
        x, y = coordenadas[i]
        exc = excluir[i]
        if exc == querer_excluidos:
            desenho.rectangle([x / reducao, y / reducao, x / reducao + lado, y / reducao + lado],
                              outline=(220, 0, 0) if exc else (0, 170, 0), width=2 if exc else 1)
desenho.rectangle([5, 5, 330, 45], fill="white")
desenho.text((10, 9), f"verde: mantidos ({(~excluir).sum()})", fill=(0, 140, 0))
desenho.text((10, 26), f"vermelho: excluidos ({excluir.sum()})", fill=(200, 0, 0))
fundo.save(f"{pasta_figuras}/mapa_filtragem.png")

# 7b. miniaturas dos excluídos (até 48 recortes, 8 por linha, 112 px cada)
excluidos = np.where(excluir)[0][:48]
if len(excluidos) > 0:
    linhas = (len(excluidos) + 7) // 8
    grelha = Image.new("RGB", (min(len(excluidos), 8) * 112, linhas * 112), "white")
    for k in range(len(excluidos)):
        i = excluidos[k]
        grelha.paste(recortes[i].resize((112, 112)), ((k % 8) * 112, (k // 8) * 112))
    grelha.save(f"{pasta_figuras}/recortes_excluidos.png")

print("Figuras em", pasta_figuras)

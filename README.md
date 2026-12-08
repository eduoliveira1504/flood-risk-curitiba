<h1 align="center">Suscetibilidade a alagamento em Curitiba</h1>

<p align="center">
  Onde a cidade tem mais chance de alagar quando chove forte, mapeado com deep learning e dados geoespaciais.<br>
  <a href="https://eduoliveira1504.github.io/flood-risk-curitiba/"><b>Abrir o painel interativo</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-conclu%C3%ADdo-2ea44f" alt="Status: concluído">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch U-Net">
  <img src="https://img.shields.io/badge/Quarto-GitHub%20Pages-75AADB" alt="Quarto no GitHub Pages">
  <img src="https://img.shields.io/badge/licen%C3%A7a-MIT-lightgrey" alt="Licença MIT">
</p>

![Painel interativo com indicadores, mapa de suscetibilidade, faixas e ranking por bacia e bairro](assets/painel.webp)

Trabalho de Conclusão de Curso em **Ciência de Dados para Negócios** na FAE Centro Universitário (Curitiba, 2026).

O projeto estima, para todo o município de Curitiba, quais áreas têm maior propensão a **alagamento**: acúmulo
de água da chuva em área urbana, quando o escoamento não dá vazão. O resultado é um índice em cinco faixas,
calculado numa grade de 200 m e publicado num painel interativo:

- **Mapa da cidade inteira:** cerca de 11 mil células de 200 m, de *muito baixa* a *muito alta*, sobre um mosaico de imagens Sentinel-2.
- **Filtros por bacia e bairro:** o mapa e os indicadores se ajustam ao recorte escolhido.
- **Rankings:** bacias hidrográficas e bairros com a maior parcela de área na faixa muito alta.
- **Chuva prevista:** previsão hora a hora do Open-Meteo, lida com os critérios de aviso do INMET.
- **Indicadores:** superfície impermeável, área analisada e o desempenho do modelo, no topo do painel.

O painel é um site estático, sem servidor: todo o processamento acontece antes, e a página só lê os dados prontos.

## Como funciona

<img src="assets/mapa.webp" align="right" width="300" alt="Mapa de suscetibilidade a alagamento de Curitiba em cinco faixas">

Alagamento depende de duas coisas ao mesmo tempo: **água gerada** e **água que fica**. O índice cruza três fatores:

1. **Impermeabilidade:** uma U-Net (encoder ResNet34) segmenta as superfícies impermeáveis a partir de um mosaico
   Sentinel-2 de 10 m (mediana de 2024). As máscaras de treino combinam a malha viária oficial com a classe
   *construído* do ESA WorldCover.
2. **Planicidade:** declividade derivada do Copernicus DEM GLO-30. Terreno plano não dá vazão para a água.
3. **Proximidade da drenagem:** distância ao curso d'água mais próximo (GeoCuritiba/IPPUC). Os fundos de vale recebem a água do entorno.

```
índice   = impermeabilidade × retenção
retenção = √(planicidade × proximidade da drenagem)
```

O índice usa produto em vez de soma porque um fator perto de zero precisa derrubar o resultado. Os fatores de
terreno são normalizados por percentil, e as faixas são cortadas por quantil.

<br clear="right">

### Desempenho do modelo

Avaliação no conjunto de teste, separado por **blocos espaciais** de 5,12 km. Assim, patches vizinhos não vazam contexto entre treino e teste.

| Dice | IoU | Precisão | Recall | Patches (treino / validação / teste) |
|:---:|:---:|:---:|:---:|:---:|
| **0,93** | 0,87 | 0,91 | 0,95 | 350 / 61 / 72 |

### Pipeline

Cada etapa é um estágio independente do CLI `floodrisk`, configurado por um único arquivo versionado
([`configs/default.yaml`](configs/default.yaml)):

```
aquisição      limite municipal · Sentinel-2 · WorldCover · DEM · malha viária · drenagem · bairros · previsão
features       máscara de impermeabilidade · declividade · distância à drenagem · patches e split espacial
modelo         treino da U-Net · avaliação (Dice, IoU, matriz de confusão) · inferência na cidade inteira
índice         composição na grade de 200 m · agregação por bacia e bairro
site           dados compactos para o painel · Quarto → GitHub Pages
```

## Escopo

- **Mede alagamento, não inundação.** Rio saindo da calha é outro fenômeno, e margem ocupada por parque fica em faixa baixa, como deve ser.
- **O índice é do território.** A chuva aparece no painel como contexto e não entra na fórmula: sem uma base de
  ocorrências para calibrar, qualquer peso seria arbitrário.
- **Não é sistema de alerta.** É uma ferramenta de apoio ao planejamento. Em emergência, ligue para a Defesa Civil no 199.
- **Fica como trabalho futuro:** chuva em tempo real, modelagem da microdrenagem (galerias e bocas de lobo) e ilhas de calor.

A metodologia completa está na [página de metodologia](https://eduoliveira1504.github.io/flood-risk-curitiba/metodologia.html) do painel.

## Rodando localmente

Precisa de Python 3.11 ou mais novo. Para treinar a U-Net, também precisa de uma GPU NVIDIA.

```sh
git clone https://github.com/eduoliveira1504/flood-risk-curitiba.git
cd flood-risk-curitiba
pip install -e ".[dev]"

# opcional: deep learning (CUDA 12.8) e derivação de terreno
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dl,terrain]"

cp .env.example .env      # credenciais do Copernicus Data Space (gratuitas)
floodrisk stages          # lista os estágios e o status de cada um
floodrisk run <estágio>   # executa um estágio
```

O site fica em [`site/`](site) e é renderizado com `quarto render site` para a pasta `docs/`, que o GitHub Pages
publica direto. Os testes rodam com `pytest`.

```
configs/   parâmetros do pipeline (fonte única de verdade)
src/       pacote floodrisk: aquisição, features, modelo, índice e relatório
site/      painel e metodologia em Quarto
docs/      site renderizado, servido pelo GitHub Pages
scripts/   análise exploratória usada no texto
reports/   métricas e figuras
tests/     testes automatizados
```

## Dados

| Base | Uso |
|---|---|
| Copernicus Sentinel-2 L2A (ESA / CDSE) | Imagens de satélite para a segmentação |
| ESA WorldCover 2021 | Áreas construídas, para as máscaras de treino |
| Copernicus DEM GLO-30 | Declividade |
| GeoCuritiba / IPPUC | Malha viária, cursos d'água, bacias e bairros |
| IBGE | Limite municipal |
| [Open-Meteo](https://open-meteo.com/) (CC-BY 4.0) | Previsão de chuva no painel |

## Equipe

- Ana Júlia Luciano Kucharski
- Eduardo de Oliveira Pereira
- Henrique Bueno de Carvalho Reis
- Jhonatan Atanazio
- Vinicius Antunes do Prado

**Orientação:** Prof. Msc. Eng. Eunelson José da Silva Júnior<br>
**Orientação no TCC I:** Prof.ª Dra. Julianna Crippa

FAE Centro Universitário · Ciência de Dados para Negócios · Curitiba, 2026

## Licença

[MIT](LICENSE).

---

## In English

**Urban flood susceptibility in Curitiba, Brazil.** This is an undergraduate thesis in Data Science for Business
(FAE Centro Universitário, 2026). A U-Net (ResNet34 encoder) segments impervious surfaces from Sentinel-2 imagery
with a Dice score of 0.93 on a spatially blocked test set. The predicted imperviousness is crossed with terrain
flatness (Copernicus DEM) and proximity to watercourses (GeoCuritiba/IPPUC) to build a five-class susceptibility
index on a 200 m grid covering the whole city. The results are published as a static
[interactive dashboard](https://eduoliveira1504.github.io/flood-risk-curitiba/) built with Quarto and Leaflet,
with filters by river basin and neighbourhood and an hourly rain forecast from Open-Meteo.

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Titanic — Survival Prediction
Autores: Gabriel Fernandes, André Castriota e Camily Kálita

Versão em script (.py) do notebook Titanic_Survival_Prediction.ipynb.
O código é o mesmo; os resultados completos (tabelas e gráficos já salvos)
estão no notebook.

Como rodar:
    pip install pandas numpy matplotlib seaborn scikit-learn
    python Titanic_Survival_Prediction.py
O arquivo titanic.csv precisa estar na mesma pasta. Os resultados aparecem
no terminal e os gráficos são salvos na pasta figs/.

Cada bloco '# %% [n]' corresponde à célula [n] do notebook.
"""



# # Titanic — Survival Prediction
#
# **Autores:** Gabriel Fernandes, André Castriota e Camily Kálita
#
# **Dataset:** *Titanic — Machine Learning from Disaster* (Kaggle) — https://www.kaggle.com/competitions/titanic
# Arquivo utilizado: `train.csv` (891 passageiros, 12 colunas). É o único arquivo da competição que traz o rótulo `Survived`; o `test.csv` do Kaggle não tem a resposta, então não serve para avaliar o modelo.
#
# **Motivação:** no naufrágio de 1912 morreram mais de 1.500 pessoas, e os botes só tinham lugar para cerca de metade de quem estava a bordo. Quem conseguiu um lugar não foi sorteado ao acaso: gênero, idade e classe social pesaram. Um modelo de classificação permite medir quanto cada um desses fatores influenciou a sobrevivência.
#
# **Pergunta:** a partir das características do passageiro (sexo, idade, classe, tarifa, família, porto de embarque), é possível prever se ele sobreviveu ao naufrágio?
#
# **Tipo de problema:** classificação binária supervisionada (`Survived` = 1 sobreviveu, 0 não sobreviveu).
#
# **Roteiro do notebook**
# 1. Análise exploratória (EDA)
# 2. Pré-processamento (engenharia de atributos, divisão treino/teste, NaNs, outliers, codificação, padronização)
# 3. Modelagem (KNN, Árvore de Decisão, Naive Bayes + ajuste de hiperparâmetros com validação cruzada)
# 4. Avaliação e interpretação (métricas, matriz de confusão, curva ROC, importância das variáveis)
# 5. Conclusão
#
# > **Como rodar:** no Colab ou no PC, deixe o `titanic.csv` na mesma pasta do notebook; no Kaggle, basta anexar a competição *Titanic* em *Input*. Depois, *Executar tudo*. Todos os resultados são reproduzíveis (semente fixa = 42).


# %% [01]
# ===== [01] Bibliotecas e configurações =====
import os                       # para checar se o arquivo existe e criar a pasta de figuras
import numpy as np              # cálculos numéricos (log, arrays)
import pandas as pd             # leitura e manipulação da tabela de dados
import matplotlib.pyplot as plt # gráficos
import seaborn as sns           # gráficos estatísticos (boxplot, heatmap) em cima do matplotlib

# scikit-learn: divisão dos dados, validação cruzada e busca de hiperparâmetros
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler          # padronização (média 0, desvio 1)
from sklearn.neighbors import KNeighborsClassifier        # modelo 1: KNN
from sklearn.tree import DecisionTreeClassifier, plot_tree  # modelo 2: Árvore de Decisão (+ desenho da árvore)
from sklearn.naive_bayes import GaussianNB                # modelo 3: Naive Bayes Gaussiano
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, classification_report)
from sklearn.inspection import permutation_importance     # importância das variáveis por permutação

SEED = 42                       # semente fixa: toda execução gera exatamente os mesmos resultados
np.random.seed(SEED)

# ----- Estilo dos gráficos (mesmas cores dos slides) -----
TINTA, TINTA2, CINZA, LINHA = '#0E1B30', '#33405A', '#6E7686', '#E7E2D7'   # textos e grade
SOBREV, NAO_SOBREV = '#B5862A', '#3D63A6'   # dourado = sobreviveu | azul = não sobreviveu
TERCEIRA = '#2E9C8A'                        # verde-azulado: 3ª série (Naive Bayes)
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'figure.dpi': 110, 'font.size': 11,
    'text.color': TINTA, 'axes.labelcolor': TINTA2, 'xtick.color': TINTA2, 'ytick.color': TINTA2,
    'axes.edgecolor': '#C9C3B6', 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,           # sem moldura em cima e à direita
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': LINHA, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 12,
    'axes.labelsize': 11, 'legend.frameon': False, 'legend.fontsize': 10,
})
# Caixas do boxplot: preenchidas com a cor e contornadas com a cor do texto.
# (assim funciona em qualquer versão do seaborn: Colab, Kaggle ou PC)
BOX = dict(boxprops=dict(edgecolor=TINTA), whiskerprops=dict(color=TINTA), capprops=dict(color=TINTA),
           medianprops=dict(color=TINTA, linewidth=1.6),
           flierprops=dict(marker='o', markersize=4, markerfacecolor='white', markeredgecolor=TINTA2))

os.makedirs('figs', exist_ok=True)   # pasta onde ficam as cópias em PNG dos gráficos

def salvar(nome):
    # Ajusta as margens, salva uma cópia do gráfico em figs/ e mostra no notebook.
    plt.tight_layout()
    plt.savefig(f'figs/{nome}.png', dpi=200)
    plt.close()   # no script: só salva, sem abrir janela
    print(f'[gráfico salvo em figs/{nome}.png]')

def tabela(df, casas=3, destacar_max=None):
    # Mostra uma tabela formatada no notebook (cabeçalho escuro, linhas alternadas).
    # casas = nº de casas decimais; destacar_max = colunas em que o maior valor ganha destaque dourado.
    # Se o código rodar fora do Jupyter (como script .py), imprime a tabela em texto.
    try:
        get_ipython                       # só existe dentro do Jupyter / Colab / Kaggle
    except NameError:
        print(df.round(casas).to_string()); return
    from IPython.display import display
    estilo = (df.style.format(precision=casas, thousands='.', decimal=',', na_rep='—')
              .set_table_styles([
                  {'selector': 'th', 'props': f'background:{TINTA}; color:white; font-weight:600; padding:6px 12px; text-align:right;'},
                  {'selector': 'th.row_heading', 'props': f'background:#F6F3EC; color:{TINTA}; text-align:left;'},
                  {'selector': 'td', 'props': f'padding:6px 12px; color:{TINTA}; border-bottom:1px solid {LINHA}; white-space:nowrap;'},
                  {'selector': 'tr:nth-child(even) td', 'props': 'background:#FBFAF7;'},
                  {'selector': '', 'props': 'border-collapse:collapse; font-size:13px;'}]))
    if destacar_max:
        estilo = estilo.highlight_max(subset=destacar_max, props='background:#F3E6C6 !important; font-weight:700;')
    display(estilo)


# %% [02]
# ===== [02] Carregamento da base =====
# titanic.csv = train.csv da competição do Kaggle (mesmo conteúdo).
# O código procura o arquivo na pasta do notebook (Colab/PC) e, se não achar,
# procura qualquer train.csv dentro de /kaggle/input (o caminho exato muda entre versões do Kaggle).
import glob
CAMINHOS = ['titanic.csv'] + sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True))
arquivo = next((c for c in CAMINHOS if os.path.exists(c)), None)   # primeiro caminho que existir
if arquivo is None:
    raise FileNotFoundError('Base não encontrada: coloque titanic.csv na pasta do notebook '
                            'ou adicione a competição Titanic em "Add Input" no Kaggle.')
df = pd.read_csv(arquivo)                                  # lê o CSV para um DataFrame (tabela)

print('Arquivo:', arquivo)
print('Formato:', df.shape)    # (linhas, colunas) -> (891, 12)
tabela(df.head(), casas=2)     # 5 primeiras linhas (— = valor ausente)


# **Dicionário das variáveis**
#
# | Coluna | Significado |
# |---|---|
# | `PassengerId` | identificador (sem valor preditivo) |
# | `Survived` | **alvo**: 1 = sobreviveu, 0 = não |
# | `Pclass` | classe do bilhete (1ª, 2ª, 3ª): indica a classe social |
# | `Name` | nome (contém o título: Mr, Mrs, Miss, Master...) |
# | `Sex` | sexo |
# | `Age` | idade em anos |
# | `SibSp` | nº de irmãos/cônjuges a bordo |
# | `Parch` | nº de pais/filhos a bordo |
# | `Ticket` | código do bilhete |
# | `Fare` | tarifa paga (em libras) |
# | `Cabin` | cabine |
# | `Embarked` | porto de embarque (C = Cherbourg, Q = Queenstown, S = Southampton) |


# ---
# # 1. Análise Exploratória (EDA)
# Objetivo: entender a estrutura da base, os tipos, os valores ausentes e quais atributos parecem se relacionar com a sobrevivência.


# %% [03]
# ===== [03] Tipos de dados e contagem de valores não nulos =====
# Mostra, para cada coluna, o tipo (int, float, object = texto) e quantos valores estão preenchidos.
# Age, Cabin e Embarked têm menos de 891 valores -> têm ausentes.
df.info()


# %% [04]
# ===== [04] Estatísticas descritivas das colunas numéricas =====
# count = valores preenchidos | mean = média | std = desvio-padrão | 25%/50%/75% = quartis (50% = mediana)
# Repare em Fare: média 32, mediana 14 e máximo 512 -> distribuição muito assimétrica (cauda longa).
tabela(df.describe(), casas=2)


# %% [05]
# ===== [05] Valores ausentes por coluna =====
ausentes = pd.DataFrame({'qtd_ausentes': df.isna().sum(),          # quantos NaN em cada coluna
                         '%': df.isna().mean() * 100})             # proporção de NaN, em %
ausentes = ausentes[ausentes.qtd_ausentes > 0].sort_values('%', ascending=False)   # só colunas com ausentes
tabela(ausentes, casas=1)


# %% [06]
# ===== [06] Distribuição da variável alvo (Survived) =====
taxa = df['Survived'].value_counts().sort_index()      # quantos 0 (não sobreviveu) e quantos 1 (sobreviveu)
print(taxa.to_dict())
print(f"Taxa de sobrevivência geral: {df['Survived'].mean():.1%}")   # média de 0/1 = proporção de 1

fig, ax = plt.subplots(figsize=(6, 3.8))
barras = ax.bar(['Não sobreviveu', 'Sobreviveu'], taxa.values, color=[NAO_SOBREV, SOBREV], width=0.5)
# rótulo em cima de cada barra: quantidade e porcentagem
ax.bar_label(barras, labels=[f'{v}  ({v / len(df):.0%})' for v in taxa.values], padding=4, color=TINTA)
ax.set_ylim(0, taxa.max() * 1.18)
ax.set_title('Distribuição da variável alvo'); ax.set_ylabel('Passageiros')
salvar('01_alvo')


# A base é **moderadamente desbalanceada** (≈ 62% não sobreviveram × 38% sobreviveram). Por isso:
# - a divisão treino/teste será **estratificada** (mantém a mesma proporção nos dois conjuntos);
# - não avaliaremos apenas a acurácia, mas também precisão, recall, F1 e AUC;
# - **referência:** um modelo “ingênuo” que responde sempre *não sobreviveu* já acerta ≈ 62%. Nosso modelo precisa superar isso com folga.


# %% [07]
# ===== [07] Taxa de sobrevivência por sexo e por classe =====
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)   # sharey: mesmo eixo y nos dois gráficos
for ax, col, nomes in [(axes[0], 'Sex', {'female': 'Mulheres', 'male': 'Homens'}),
                       (axes[1], 'Pclass', {1: '1ª classe', 2: '2ª classe', 3: '3ª classe'})]:
    t = df.groupby(col)['Survived'].mean()          # média de Survived em cada grupo = taxa de sobrevivência
    b = ax.bar([nomes[i] for i in t.index], t.values, color=SOBREV, width=0.5)
    ax.bar_label(b, labels=[f'{v:.0%}' for v in t.values], padding=4, color=TINTA)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))   # eixo y em %
axes[0].set_ylabel('Taxa de sobrevivência')
axes[0].set_title('Por sexo'); axes[1].set_title('Por classe')
salvar('02_sexo_classe')

# Tabela cruzada: taxa de sobrevivência para cada combinação sexo × classe
tabela(pd.crosstab(df.Sex, df.Pclass, values=df.Survived, aggfunc='mean'), casas=2)


# %% [08]
# ===== [08] Idade × sobrevivência =====
fig, ax = plt.subplots(figsize=(8.5, 3.8))
faixas = np.arange(0, 85, 5)                          # intervalos de 5 em 5 anos (0-5, 5-10, ...)
for desloc, alvo, cor, rotulo in [(-1.15, 0, NAO_SOBREV, 'Não sobreviveu'), (1.15, 1, SOBREV, 'Sobreviveu')]:
    idades = df.loc[df.Survived == alvo, 'Age'].dropna()      # idades de cada grupo (sem os ausentes)
    contagem, _ = np.histogram(idades, bins=faixas)           # quantos passageiros em cada faixa
    # barras lado a lado: azul à esquerda e dourado à direita do centro de cada faixa
    ax.bar(faixas[:-1] + 2.5 + desloc, contagem, width=2.3, color=cor, label=rotulo)
ax.set_xticks(faixas[::2])
ax.set_title('Distribuição de idade por desfecho'); ax.set_xlabel('Idade (anos)'); ax.set_ylabel('Passageiros')
ax.legend()
salvar('03_idade')

# Taxa de sobrevivência por faixa etária (coluna criada só para esta análise e apagada em seguida)
df['FaixaEtaria'] = pd.cut(df.Age, [0, 12, 18, 30, 50, 80], labels=['0-12', '13-18', '19-30', '31-50', '51-80'])
tabela(df.groupby('FaixaEtaria', observed=True)['Survived'].agg(taxa='mean', passageiros='count'), casas=2)
df = df.drop(columns='FaixaEtaria')


# %% [09]
# ===== [09] Tarifa (Fare): distribuição e outliers =====
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(df.Fare, bins=40, color=NAO_SOBREV, edgecolor='white', linewidth=0.6)
axes[0].set_title('Distribuição da tarifa'); axes[0].set_xlabel('Tarifa (£)'); axes[0].set_ylabel('Passageiros')
# boxplot: a caixa vai do 1º ao 3º quartil, a linha do meio é a mediana, os pontos são outliers
sns.boxplot(data=df, x='Pclass', y='Fare', ax=axes[1], color=SOBREV, width=0.5, **BOX)
axes[1].set_title('Tarifa por classe'); axes[1].set_xlabel('Classe'); axes[1].set_ylabel('Tarifa (£)')
salvar('04_fare')
print(df.groupby('Survived')['Fare'].median().rename('mediana da tarifa').to_dict())


# %% [10]
# ===== [10] Correlação entre as variáveis numéricas =====
# Sex é texto; aqui ele vira 0/1 (Sex_male) só para entrar na correlação.
tmp = df[['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']].copy()
tmp['Sex_male'] = (df.Sex == 'male').astype(int)
fig, ax = plt.subplots(figsize=(7.2, 5.6))
# Correlação de Pearson: -1 (relação inversa) a +1 (relação direta); 0 = sem relação linear
paleta = sns.blend_palette([NAO_SOBREV, '#F4F1EA', SOBREV], as_cmap=True)   # azul ← neutro → dourado
sns.heatmap(tmp.corr(), annot=True, fmt='.2f', cmap=paleta, vmin=-1, vmax=1, ax=ax,
            linewidths=2, linecolor='white', annot_kws={'color': TINTA}, cbar_kws={'shrink': .8})
ax.grid(False); ax.tick_params(length=0)
ax.set_title('Matriz de correlação')
salvar('05_correlacao')


# **Principais achados da EDA**
# - **Sexo** é o fator mais forte: ≈ 74% das mulheres sobreviveram contra ≈ 19% dos homens (política “mulheres e crianças primeiro”). Correlação de `Sex_male` com `Survived`: −0,54.
# - **Classe**: 63% na 1ª classe × 24% na 3ª. Classe e tarifa estão correlacionadas (−0,55).
# - **Idade**: crianças de até 12 anos tiveram sobrevivência bem maior; o efeito da idade é **não linear** (correlação quase zero, mas faixas bem diferentes).
# - **Tarifa** é muito assimétrica, com outliers (até £512), e será tratada no pré-processamento.
# - **Ausentes:** `Cabin` (77%), `Age` (20%), `Embarked` (2 linhas).


# ---
# # 2. Pré-processamento
# Ordem adotada para evitar **vazamento de dados** (*data leakage*), isto é, o teste “vazar” informação para o treino:
# 1. Engenharia de atributos que **não usa estatísticas** da base (extrair título, tamanho da família, indicador de cabine).
# 2. **Divisão treino/teste estratificada (80/20).**
# 3. Tudo que “aprende” com os dados (mediana para imputar, moda, limites de outlier, média/desvio da padronização) é calculado **somente no treino** e depois aplicado no teste.


# %% [11]
# ===== [11] Engenharia de atributos =====
dados = df.copy()    # trabalha numa cópia; df original fica intacto

# Título extraído do nome com expressão regular:
# "Braund, Mr. Owen Harris" -> pega o texto entre a vírgula e o ponto -> "Mr"
dados['Title'] = dados.Name.str.extract(r',\s*([^\.]+)\.')[0].str.strip()
print('Títulos originais:', dados.Title.value_counts().to_dict())

# Unifica sinônimos (Mlle e Ms = Miss; Mme = Mrs) e junta os títulos raros (Dr, Rev, Col...) em "Rare"
dados['Title'] = dados.Title.replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})
dados.loc[~dados.Title.isin(['Mr', 'Mrs', 'Miss', 'Master']), 'Title'] = 'Rare'

# Tamanho da família = irmãos/cônjuge + pais/filhos + a própria pessoa
dados['FamilySize'] = dados.SibSp + dados.Parch + 1
dados['IsAlone'] = (dados.FamilySize == 1).astype(int)      # 1 = viajava sozinho

# Cabin tem 77% de ausentes: não dá para imputar com segurança.
# Aproveitamos só a informação "tinha cabine registrada?" (1/0).
dados['HasCabin'] = dados.Cabin.notna().astype(int)

# Remove colunas sem valor preditivo (Id, Ticket) ou já aproveitadas (Name -> Title, Cabin -> HasCabin)
dados = dados.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])
print('Títulos agrupados:', dados.Title.value_counts().to_dict())
tabela(dados.groupby('Title').Survived.agg(taxa_sobrevivencia='mean', passageiros='count'), casas=2)


# %% [12]
# ===== [12] Divisão treino / teste (estratificada) =====
X = dados.drop(columns='Survived')   # X = atributos de entrada
y = dados['Survived']                # y = alvo (o que queremos prever)

# test_size=0.2 -> 20% para teste | stratify=y -> mesma proporção de sobreviventes nos dois conjuntos
# random_state=SEED -> a divisão é sempre a mesma
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print('Treino:', X_train.shape, '| Teste:', X_test.shape)
print(f'Taxa de sobrevivência — treino: {y_train.mean():.1%} | teste: {y_test.mean():.1%}')


# %% [13]
# ===== [13] Tratamento de valores ausentes =====
X_train, X_test = X_train.copy(), X_test.copy()     # cópias independentes (evita avisos do pandas)
print('Ausentes antes (treino):', X_train.isna().sum()[X_train.isna().sum() > 0].to_dict())

# Age: mediana da idade POR TÍTULO, calculada só no treino.
# Master = meninos, Miss inclui meninas -> imputação bem mais precisa que uma mediana geral.
med_idade = X_train.groupby('Title').Age.median()
print('Mediana de idade por título (treino):', med_idade.round(1).to_dict())
for X_ in (X_train, X_test):                          # aplica a MESMA regra no treino e no teste
    X_['Age'] = X_['Age'].fillna(X_['Title'].map(med_idade))

# Embarked: moda (valor mais frequente) do treino; são só 2 ausentes
moda_emb = X_train.Embarked.mode()[0]
for X_ in (X_train, X_test):
    X_['Embarked'] = X_['Embarked'].fillna(moda_emb)

print('Ausentes depois — treino:', int(X_train.isna().sum().sum()), '| teste:', int(X_test.isna().sum().sum()))


# %% [14]
# ===== [14] Detecção de outliers (método do IQR, calculado no treino) =====
# IQR = Q3 - Q1. É outlier o valor abaixo de Q1 - 1,5·IQR ou acima de Q3 + 1,5·IQR.
for col in ['Age', 'Fare', 'FamilySize']:
    q1, q3 = X_train[col].quantile([.25, .75])
    iqr = q3 - q1
    lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = ((X_train[col] < lim_inf) | (X_train[col] > lim_sup)).sum()     # quantos ficam fora dos limites
    print(f'{col:<10} limite sup. IQR = {lim_sup:7.2f} | outliers no treino: {n} ({n / len(X_train):.1%})')


# **Decisão sobre outliers:** os valores extremos são **reais** (passageiros de 1ª classe pagaram até £512; famílias grandes existiram), então **não removemos linhas**, porque perderíamos justamente casos informativos.
# Em vez disso, aplicamos uma **transformação logarítmica** em `Fare` (`log(1 + Fare)`), que comprime a cauda longa e reduz a influência dos extremos sobre modelos baseados em distância (KNN). Usamos `1 + Fare` porque há tarifas iguais a 0 e log(0) não existe.


# %% [15]
# ===== [15] Tratamento: log(1 + Fare) =====
fare_antes = X_train.Fare.copy()            # guarda a versão original só para comparar no gráfico
for X_ in (X_train, X_test):
    X_['Fare'] = np.log1p(X_['Fare'])       # log1p(x) = log(1 + x); não depende de estatística da base

fig, axes = plt.subplots(1, 2, figsize=(11, 3))
sns.boxplot(x=fare_antes, ax=axes[0], color=NAO_SOBREV, width=0.45, **BOX)
axes[0].set_title('Fare original'); axes[0].set_xlabel('Tarifa (£)')
sns.boxplot(x=X_train.Fare, ax=axes[1], color=SOBREV, width=0.45, **BOX)
axes[1].set_title('Fare após log(1 + x)'); axes[1].set_xlabel('log(1 + tarifa)')
for ax in axes: ax.grid(axis='x'); ax.grid(axis='y', visible=False)
salvar('06_outliers_fare')
# skew = assimetria: 0 = simétrico; quanto maior, mais longa a cauda à direita
print(f'Assimetria (skew) — antes: {fare_antes.skew():.2f} | depois: {X_train.Fare.skew():.2f}')


# %% [16]
# ===== [16] Codificação das variáveis categóricas =====
# Sex: só 2 valores -> vira 0/1 (1 = homem, 0 = mulher)
for X_ in (X_train, X_test):
    X_['Sex'] = (X_['Sex'] == 'male').astype(int)

# Embarked e Title: nominais (sem ordem) -> One-Hot Encoding: uma coluna 0/1 para cada categoria.
# drop_first=True remove a 1ª categoria de cada variável (ela fica implícita quando todas as outras são 0)
# e evita colunas redundantes.
X_train = pd.get_dummies(X_train, columns=['Embarked', 'Title'], drop_first=True, dtype=int)
X_test = pd.get_dummies(X_test, columns=['Embarked', 'Title'], drop_first=True, dtype=int)
# reindex: garante que o teste tenha exatamente as mesmas colunas, na mesma ordem, do treino
# (se alguma categoria faltasse no teste, a coluna seria criada com zeros)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
# Pclass já é numérica e ordinal (1 < 2 < 3), então fica como está.

print(f'Atributos finais ({X_train.shape[1]}):', list(X_train.columns))
tabela(X_train.head(), casas=2)


# %% [17]
# ===== [17] Padronização (StandardScaler: média 0, desvio 1) =====
# Necessária para o KNN, que mede distâncias: sem ela, Age (0 a 80) pesaria muito mais que Sex (0 ou 1).
# fit -> aprende média e desvio SÓ no treino | transform -> aplica (x - média) / desvio no treino e no teste
scaler = StandardScaler().fit(X_train)
X_train_s = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
tabela(X_train_s.describe().loc[['mean', 'std']], casas=2)    # confere: médias 0 e desvios 1 no treino


# **Resumo do pré-processamento**
#
# | Etapa | O que foi feito |
# |---|---|
# | Atributos novos | `Title` (do nome), `FamilySize`, `IsAlone`, `HasCabin` |
# | Removidos | `PassengerId`, `Name`, `Ticket`, `Cabin` |
# | Divisão | 80% treino (712) / 20% teste (179), estratificada |
# | Ausentes | `Age` → mediana por título; `Embarked` → moda; `Cabin` → indicador |
# | Outliers | mantidos (são reais); `Fare` → log(1+x) |
# | Codificação | `Sex` binária; `Embarked` e `Title` one-hot |
# | Padronização | StandardScaler ajustado no treino |


# ---
# # 3. Modelagem
# Comparamos três classificadores:
# - **KNN**: classifica pelo voto dos *k* vizinhos mais próximos (usa a base padronizada).
# - **Árvore de Decisão**: aprende regras do tipo “se… então”, fáceis de interpretar.
# - **Naive Bayes (Gaussiano)**: probabilístico; assume que os atributos são independentes entre si.
#
# Primeiro treinamos cada modelo com parâmetros padrão (*baseline*); depois **ajustamos os hiperparâmetros** com `GridSearchCV` e **validação cruzada estratificada de 5 folds** apenas no conjunto de treino. O teste só é usado no final, uma única vez.
#
# > **Validação cruzada (5 folds):** o treino é dividido em 5 partes; o modelo treina em 4 e é avaliado na 5ª, cinco vezes, trocando a parte de avaliação. A nota final é a média das 5 rodadas.


# %% [18]
# ===== [18] Baseline: os três modelos com parâmetros padrão =====
# StratifiedKFold: 5 folds mantendo a proporção de sobreviventes; shuffle embaralha antes de dividir
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

baseline = {
    'KNN (k=5)': KNeighborsClassifier(),                       # padrão: k = 5 vizinhos
    'Árvore (sem limite)': DecisionTreeClassifier(random_state=SEED),   # padrão: cresce sem limite
    'Naive Bayes': GaussianNB(),
}
# cross_val_score devolve a acurácia de cada um dos 5 folds
res_base = {nome: cross_val_score(m, X_train_s, y_train, cv=cv, scoring='accuracy')
            for nome, m in baseline.items()}
tabela(pd.DataFrame({'acurácia média (CV)': {k: v.mean() for k, v in res_base.items()},
                     'desvio': {k: v.std() for k, v in res_base.items()}}), destacar_max=['acurácia média (CV)'])


# A árvore **sem limite de profundidade** praticamente decora o treino (*overfitting*): quase 99% de acerto no treino, mas só ≈ 79% na validação. Isso motiva o ajuste de hiperparâmetros.


# %% [19]
# ===== [19] Overfitting da árvore sem limite =====
arv_livre = DecisionTreeClassifier(random_state=SEED).fit(X_train_s, y_train)
print(f'Árvore sem limite — acurácia no TREINO: {arv_livre.score(X_train_s, y_train):.3f} '
      f'| profundidade: {arv_livre.get_depth()} níveis')


# %% [20]
# ===== [20] Ajuste do KNN =====
# GridSearchCV testa TODAS as combinações da grade e escolhe a de maior acurácia média na validação cruzada:
#   n_neighbors = k (1 a 30) | weights = voto igual ou ponderado pela distância | p = 1 (Manhattan) ou 2 (Euclidiana)
grid_knn = GridSearchCV(KNeighborsClassifier(),
                        {'n_neighbors': list(range(1, 31)), 'weights': ['uniform', 'distance'], 'p': [1, 2]},
                        cv=cv, scoring='accuracy', n_jobs=-1).fit(X_train_s, y_train)   # n_jobs=-1: usa todos os núcleos
print('Melhores parâmetros KNN:', grid_knn.best_params_, '| acurácia CV: %.3f' % grid_knn.best_score_)

# Curva: acurácia na validação em função de k (fixando weights e p nos melhores valores)
r = pd.DataFrame(grid_knn.cv_results_)
r = r[(r.param_weights == grid_knn.best_params_['weights']) & (r.param_p == grid_knn.best_params_['p'])]
k_best = grid_knn.best_params_['n_neighbors']
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(r.param_n_neighbors, r.mean_test_score, color=NAO_SOBREV, lw=2, marker='o', ms=4)
ax.scatter([k_best], [grid_knn.best_score_], s=90, color=SOBREV, zorder=3, edgecolor='white', linewidth=1.5)
ax.annotate(f'melhor: k = {k_best}', (k_best, grid_knn.best_score_), xytext=(14, -4),
            textcoords='offset points', va='top', color=TINTA, fontweight='bold')
ax.set_title('KNN — acurácia (CV) × número de vizinhos k')
ax.set_xlabel('k'); ax.set_ylabel('Acurácia média (5 folds)')
salvar('07_knn_k')


# %% [21]
# ===== [21] Ajuste da Árvore de Decisão =====
#   max_depth = profundidade máxima (2 a 10) | min_samples_leaf = mínimo de passageiros em cada folha
#   criterion = medida de impureza usada para escolher as divisões (gini ou entropia)
grid_arv = GridSearchCV(DecisionTreeClassifier(random_state=SEED),
                        {'max_depth': list(range(2, 11)), 'min_samples_leaf': [1, 2, 5, 10, 20],
                         'criterion': ['gini', 'entropy']},
                        cv=cv, scoring='accuracy', n_jobs=-1).fit(X_train_s, y_train)
print('Melhores parâmetros Árvore:', grid_arv.best_params_, '| acurácia CV: %.3f' % grid_arv.best_score_)

# Curva treino × validação por profundidade: mostra onde começa o overfitting
prof, tr, va = range(1, 16), [], []
for d in prof:
    m = DecisionTreeClassifier(max_depth=d, random_state=SEED,
                               min_samples_leaf=grid_arv.best_params_['min_samples_leaf'],
                               criterion=grid_arv.best_params_['criterion'])
    va.append(cross_val_score(m, X_train_s, y_train, cv=cv).mean())   # acurácia na validação
    tr.append(m.fit(X_train_s, y_train).score(X_train_s, y_train))     # acurácia no próprio treino
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(prof, tr, color=NAO_SOBREV, lw=2, marker='o', ms=4, label='Treino')
ax.plot(prof, va, color=SOBREV, lw=2, marker='o', ms=4, label='Validação (CV)')
ax.axvline(grid_arv.best_params_['max_depth'], color=CINZA, ls='--', lw=1)
ax.set_title('Árvore — acurácia × profundidade máxima')
ax.set_xlabel('max_depth'); ax.set_ylabel('Acurácia'); ax.legend(loc='center right')
salvar('08_arvore_profundidade')


# %% [22]
# ===== [22] Ajuste do Naive Bayes =====
# var_smoothing: valor somado às variâncias para estabilizar o cálculo. Testamos de 10^-12 a 10^1.
grid_nb = GridSearchCV(GaussianNB(), {'var_smoothing': np.logspace(-12, 1, 27)},
                       cv=cv, scoring='accuracy').fit(X_train_s, y_train)
print('Melhor var_smoothing: %.2e | acurácia CV: %.3f' % (grid_nb.best_params_['var_smoothing'], grid_nb.best_score_))


# %% [23]
# ===== [23] Comparação na validação cruzada (antes x depois do ajuste) =====
# best_estimator_ = o modelo já treinado com os melhores hiperparâmetros encontrados
modelos = {'KNN': grid_knn.best_estimator_, 'Árvore de Decisão': grid_arv.best_estimator_, 'Naive Bayes': grid_nb.best_estimator_}
cv_aj = {n: cross_val_score(m, X_train_s, y_train, cv=cv) for n, m in modelos.items()}
comp_cv = pd.DataFrame({
    'Baseline (CV)': [res_base['KNN (k=5)'].mean(), res_base['Árvore (sem limite)'].mean(), res_base['Naive Bayes'].mean()],
    'Ajustado (CV)': [cv_aj[n].mean() for n in modelos],
    'Desvio (CV)': [cv_aj[n].std() for n in modelos],
}, index=list(modelos)).round(3)
tabela(comp_cv, destacar_max=['Ajustado (CV)'])


# **Escolha do modelo final, feita ANTES de olhar o teste**, com base apenas na validação cruzada:
# - escolhemos o modelo de maior acurácia média na CV;
# - **regra de desempate:** se a Árvore de Decisão ficar a menos de 1 desvio-padrão do melhor, preferimos a Árvore, porque ela é **interpretável** (gera regras explicáveis). Diferenças menores que a variação entre os folds não são confiáveis.


# %% [24]
# ===== [24] Escolha do modelo final (regra definida antes do teste) =====
lider = comp_cv['Ajustado (CV)'].idxmax()                                              # maior acurácia na CV
dif = comp_cv.loc[lider, 'Ajustado (CV)'] - comp_cv.loc['Árvore de Decisão', 'Ajustado (CV)']   # distância da Árvore até o líder
melhor = 'Árvore de Decisão' if dif < comp_cv.loc[lider, 'Desvio (CV)'] else lider    # aplica a regra de desempate
print(f'Maior acurácia na CV: {lider} | diferença para a Árvore: {dif:.3f} (desvio do líder: {comp_cv.loc[lider, "Desvio (CV)"]:.3f})')
print('=> Modelo final escolhido:', melhor)


# %% [25]
# ===== [25] Desenho da árvore final =====
# Para os limiares aparecerem em unidades reais (anos, log da tarifa...), treinamos a MESMA árvore
# (mesmos hiperparâmetros) nos dados NÃO padronizados. Árvores não dependem de escala, então as
# previsões são idênticas, como a linha abaixo confere.
arvore_vis = DecisionTreeClassifier(random_state=SEED, **grid_arv.best_params_).fit(X_train, y_train)
print('Previsões idênticas às da árvore padronizada:',
      (arvore_vis.predict(X_test) == grid_arv.best_estimator_.predict(X_test_s)).all())

fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(arvore_vis, feature_names=list(X_train.columns), class_names=['Não sobr.', 'Sobreviveu'],
          filled=False, impurity=False, proportion=True, rounded=True, precision=2, fontsize=12, ax=ax)
for t in ax.texts:                                   # pinta as caixas da árvore com as cores do projeto
    t.set_color(TINTA)
    caixa = t.get_bbox_patch()
    if caixa:
        sobrevive = 'Sobreviveu' in t.get_text()
        caixa.set(facecolor='#F7EFDC' if sobrevive else '#EAF0F8', edgecolor=SOBREV if sobrevive else NAO_SOBREV, linewidth=1.4)
ax.set_title(f'Árvore de Decisão final (profundidade {arvore_vis.get_depth()})  ·  Fare em log(1 + tarifa)')
salvar('09_arvore')


# > **Como ler:** cada caixa mostra a regra (ex.: `Title_Mr <= 0.5`: quem **não** é homem adulto vai para a esquerda), a fração dos passageiros do treino que chegou ali (`samples`), a proporção [não sobreviveu, sobreviveu] (`value`) e a classe prevista. Caixas douradas preveem *sobreviveu*; azuis, *não sobreviveu*. A primeira divisão separa homens adultos de mulheres e crianças; em seguida, a classe e o tamanho da família decidem.


# ---
# # 4. Avaliação e Interpretação
# Agora sim usamos o **conjunto de teste** (179 passageiros nunca vistos pelos modelos).
#
# Métricas (classe positiva = **sobreviveu**):
# - **Acurácia** = acertos / total
# - **Precisão** = dos que o modelo disse que sobreviveram, quantos sobreviveram de fato
# - **Recall (sensibilidade)** = dos que sobreviveram, quantos o modelo encontrou
# - **Especificidade** = dos que morreram, quantos o modelo acertou
# - **F1** = média harmônica de precisão e recall
# - **AUC-ROC** = capacidade de ordenar sobreviventes acima de não sobreviventes (0,5 = aleatório, 1 = perfeito)


# %% [26]
# ===== [26] Métricas dos três modelos no teste =====
linhas, probs = {}, {}
for nome, m in modelos.items():
    pred = m.predict(X_test_s)                         # classe prevista (0 ou 1)
    prob = m.predict_proba(X_test_s)[:, 1]             # probabilidade prevista de sobreviver (usada na AUC/ROC)
    probs[nome] = prob
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()   # VN, FP, FN, VP
    linhas[nome] = {'Acurácia': accuracy_score(y_test, pred), 'Precisão': precision_score(y_test, pred),
                    'Recall': recall_score(y_test, pred), 'Especificidade': tn / (tn + fp),
                    'F1': f1_score(y_test, pred), 'AUC-ROC': roc_auc_score(y_test, prob)}
metricas = pd.DataFrame(linhas).T.round(3)
print(f'Referência (chutar sempre "não sobreviveu"): acurácia = {1 - y_test.mean():.3f}')
tabela(metricas, destacar_max=list(metricas.columns))


# %% [27]
# ===== [27] Gráfico comparativo das métricas no teste =====
cores = {'KNN': NAO_SOBREV, 'Árvore de Decisão': SOBREV, 'Naive Bayes': TERCEIRA}
fig, ax = plt.subplots(figsize=(9.5, 4.2))
x = np.arange(metricas.shape[1]); w = 0.26               # posição de cada grupo de barras e largura da barra
for i, (nome, linha) in enumerate(metricas.iterrows()):
    ax.bar(x + (i - 1) * w, linha.values, width=w, color=cores[nome], label=nome, edgecolor='white', linewidth=1.5)
ax.set_xticks(x, metricas.columns); ax.set_ylim(0.5, 1.02); ax.set_ylabel('Valor no teste')
ax.legend(ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0))
ax.set_title('Comparação dos modelos no conjunto de teste', pad=30)
salvar('10_comparacao_metricas')


# %% [28]
# ===== [28] Relatório detalhado do modelo final =====
# (modelo escolhido na etapa [24], pela validação cruzada, e não pelo resultado no teste)
modelo_final = modelos[melhor]
pred_final = modelo_final.predict(X_test_s)
print('Modelo final:', melhor, '\n')
# support = quantos passageiros de cada classe existem no teste
print(classification_report(y_test, pred_final, target_names=['Não sobreviveu', 'Sobreviveu'], digits=3))


# %% [29]
# ===== [29] Matriz de confusão do modelo final =====
# Linhas = classe real | colunas = classe prevista
cm = confusion_matrix(y_test, pred_final)
fig, ax = plt.subplots(figsize=(5.4, 4.4))
sns.heatmap(cm, annot=True, fmt='d', cmap=sns.light_palette(SOBREV, as_cmap=True), cbar=False,
            linewidths=3, linecolor='white', annot_kws={'size': 20, 'weight': 'bold'},
            xticklabels=['Não sobreviveu', 'Sobreviveu'], yticklabels=['Não sobreviveu', 'Sobreviveu'], ax=ax)
ax.grid(False); ax.tick_params(length=0)
ax.set_xlabel('Previsto'); ax.set_ylabel('Real'); ax.set_title(f'Matriz de confusão — {melhor}')
salvar('11_matriz_confusao')
tn, fp, fn, tp = cm.ravel()
print(f'VN={tn} (morreu, previsto morreu)  FP={fp} (morreu, previsto sobreviveu)')
print(f'FN={fn} (sobreviveu, previsto morreu)  VP={tp} (sobreviveu, previsto sobreviveu)')


# %% [30]
# ===== [30] Curvas ROC dos três modelos =====
# Para cada limiar de probabilidade, a curva mostra a taxa de verdadeiros positivos (recall)
# contra a de falsos positivos. Quanto mais perto do canto superior esquerdo, melhor; AUC = área sob a curva.
fig, ax = plt.subplots(figsize=(5.6, 4.8))
for nome, prob in probs.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    ax.plot(fpr, tpr, lw=2, color=cores[nome], label=f'{nome}  ({roc_auc_score(y_test, prob):.3f})')
ax.plot([0, 1], [0, 1], ls='--', color=CINZA, lw=1, label='Aleatório  (0.500)')
ax.grid(axis='x')
ax.set_xlabel('Falsos positivos (1 − especificidade)'); ax.set_ylabel('Verdadeiros positivos (recall)')
ax.set_title('Curva ROC — conjunto de teste'); ax.legend(loc='lower right', title='AUC')
salvar('12_roc')


# %% [31]
# ===== [31] Importância das variáveis =====
# (a) Permutação, no TESTE, com o modelo final: embaralha uma coluna por vez e mede quanto a acurácia cai.
#     Se cair muito, o modelo depende daquela variável. Repetimos 30 vezes e tiramos a média.
perm = permutation_importance(modelo_final, X_test_s, y_test, n_repeats=30, random_state=SEED, scoring='accuracy')
imp_perm = pd.Series(perm.importances_mean, index=X_train.columns).sort_values()
# (b) Importância de Gini da árvore: quanto cada variável reduziu a impureza nas divisões (soma 1).
imp_arv = pd.Series(grid_arv.best_estimator_.feature_importances_, index=X_train.columns).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, imp, cor, titulo, rotulo in [(axes[0], imp_perm, SOBREV, f'Por permutação ({melhor})', 'Queda média na acurácia'),
                                     (axes[1], imp_arv, NAO_SOBREV, 'Na árvore (Gini)', 'Importância relativa')]:
    top = imp.tail(8)                                  # as 8 mais importantes
    ax.barh(top.index, top.values, color=cor, height=0.6)
    ax.set_title(titulo); ax.set_xlabel(rotulo)
    ax.grid(axis='x'); ax.grid(axis='y', visible=False)
salvar('13_importancia')
print('Permutação (top 5):', imp_perm.sort_values(ascending=False).head(5).round(3).to_dict())
print('Árvore (top 5):', imp_arv.sort_values(ascending=False).head(5).round(3).to_dict())


# %% [32]
# ===== [32] Exemplos práticos: probabilidade de sobreviver para perfis hipotéticos =====
def perfil(pclass, sexo, idade, sibsp, parch, fare, emb, titulo, cabine):
    # Monta um passageiro com o MESMO pré-processamento do treino (log da tarifa, one-hot, padronização)
    # e devolve a probabilidade de sobreviver prevista pelo modelo final.
    p = pd.DataFrame([dict(Pclass=pclass, Sex=sexo, Age=idade, SibSp=sibsp, Parch=parch, Fare=np.log1p(fare),
                           FamilySize=sibsp + parch + 1, IsAlone=int(sibsp + parch == 0), HasCabin=cabine)])
    for c in X_train.columns:                          # colunas one-hot: 1 só na categoria do passageiro
        if c.startswith('Embarked_'): p[c] = int(c == f'Embarked_{emb}')
        if c.startswith('Title_'): p[c] = int(c == f'Title_{titulo}')
    p = p[X_train.columns]                             # mesma ordem de colunas do treino
    p_s = pd.DataFrame(scaler.transform(p), columns=X_train.columns)   # mesma padronização do treino
    return modelo_final.predict_proba(p_s)[0, 1]

#                                                  classe sexo idade sibsp parch tarifa porto título cabine
exemplos = {
    'Mulher, 1ª classe, 30 anos, com cabine':        perfil(1, 0, 30, 1, 0, 80, 'C', 'Mrs', 1),
    'Menino (Master), 3ª classe, 5 anos, família 5': perfil(3, 1, 5, 3, 1, 30, 'S', 'Master', 0),
    'Homem, 3ª classe, 25 anos, sozinho':            perfil(3, 1, 25, 0, 0, 8, 'S', 'Mr', 0),
    'Homem, 1ª classe, 45 anos, com cabine':         perfil(1, 1, 45, 0, 0, 60, 'S', 'Mr', 1),
}
tabela((pd.Series(exemplos, name='P(sobreviver) %') * 100).to_frame(), casas=0)


# **Interpretação**
# - **`Title_Mr` domina** as duas medidas de importância: ser homem adulto é o sinal mais forte de não sobrevivência. `Sex` aparece com importância ≈ 0 **não porque sexo não importa**, mas porque a informação já está contida em `Title_Mr` (atributos redundantes: a árvore usa só um deles).
# - **Classe (`Pclass`)** é o 2º fator: mulheres da 1ª e 2ª classe sobreviveram mais de 90%; na 3ª classe, só 50%.
# - **Tamanho da família (`FamilySize`)**: famílias grandes (5+) da 3ª classe quase não sobreviveram; por isso até um menino de 5 anos nessa situação recebe probabilidade baixa. O modelo capturou uma **interação** entre classe e família que a análise univariada não mostrava.
# - **Erros:** o modelo é mais **conservador**: erra mais deixando de identificar sobreviventes (FN = 19) do que apontando sobreviventes falsos (FP = 11). Especificidade de 90% contra recall de 72,5%. Os sobreviventes “atípicos” (homens que se salvaram, mulheres da 3ª classe que morreram) são os mais difíceis.


# ---
# # 5. Conclusão
# Os números abaixo são impressos a partir dos resultados calculados acima.


# %% [33]
# ===== [33] Conclusão =====
best = metricas.loc[melhor]     # linha de métricas do modelo final
print(f'''RESPOSTA À PERGUNTA: sim, é possível prever a sobrevivência com bom desempenho.

- Modelo final: {melhor}
- No teste (179 passageiros): acurácia {best["Acurácia"]:.1%}, precisão {best["Precisão"]:.1%}, recall {best["Recall"]:.1%},
  F1 {best["F1"]:.3f}, AUC {best["AUC-ROC"]:.3f}
- Referência de "chutar sempre não sobreviveu": {1 - y_test.mean():.1%} de acurácia.
- Variáveis mais relevantes: título (resume sexo + idade: Mr = homem adulto, Master = menino),
  classe do bilhete e tamanho da família.

Limitações: base pequena (891 linhas); Cabin quase toda ausente; Age imputada em 20% dos casos;
o padrão aprendido reflete as regras sociais de 1912 e não generaliza para outros contextos.''')

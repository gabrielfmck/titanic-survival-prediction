# Titanic — Survival Prediction

**Autores:** Gabriel Fernandes, André Castriota e Camily Kálita

Um modelo de classificação que prevê quem sobreviveu ao naufrágio do Titanic a partir dos dados de cada passageiro,
e mostra **quais fatores mais pesaram** na chance de sobreviver.

## Contexto

Na madrugada de 15 de abril de 1912, o RMS Titanic afundou no Atlântico Norte na sua viagem inaugural.
Morreram mais de 1.500 pessoas, e os botes salva-vidas tinham lugar para mais ou menos metade de quem estava a bordo.

Quem conseguiu um lugar nos botes não foi escolhido por sorteio. A regra de "mulheres e crianças primeiro" e a
classe do bilhete pesaram muito: a 1ª classe ficava mais perto do convés e dos botes, e a 3ª ficava nos andares mais baixos.
Isso deixou um padrão nos dados, e um modelo de aprendizado de máquina consegue aprender esse padrão e medir quanto cada fator contou.

**Pergunta:** a partir do sexo, da idade, da classe, da tarifa, da família e do porto de embarque, dá para prever se um passageiro sobreviveu?

**Resposta curta:** sim. A Árvore de Decisão final acerta **83,2%** dos passageiros que ela nunca viu.
Para comparar, chutar sempre "não sobreviveu" acerta 61,5%.

## O que os dados mostram

| | Taxa de sobrevivência |
|---|---|
| Mulheres | ≈ 74% |
| Homens | ≈ 19% |
| 1ª classe | 63% |
| 3ª classe | 24% |
| Crianças até 12 anos | bem acima da média |

![Sobrevivência por sexo e classe](figs/02_sexo_classe.png)

O sexo é o fator mais forte, seguido da classe. A idade tem um efeito que não é linear: crianças pequenas
sobreviveram muito mais, mas entre adultos a idade quase não faz diferença.

## Como o modelo foi construído

**1. Análise exploratória.** Estudamos a distribuição de cada variável, os valores ausentes, os outliers e a relação de cada variável com a sobrevivência.

**2. Pré-processamento:**
- **Título extraído do nome** (Mr, Mrs, Miss, Master ou Rare). O título junta sexo e idade numa única variável: "Master" é menino e "Mr" é homem adulto.
- **Idades faltantes** (20% da base) preenchidas com a mediana do título. Assim, um "Master" sem idade recebe 3 anos, e não os 28 da mediana geral.
- **Novas variáveis:** `FamilySize` (tamanho da família a bordo), `IsAlone` e `HasCabin`. A cabine estava ausente em 77% dos casos, então virou um indicador de "tinha cabine registrada".
- **Tarifa:** a tarifa ia até £512. Esses valores são reais, então em vez de remover as linhas aplicamos `log(1 + tarifa)` para comprimir a cauda.
- **Codificação e padronização:** codificação one-hot e padronização (`StandardScaler`).
- **Sem vazamento de dados:** tudo o que é calculado a partir da base é ajustado só no treino, depois da divisão estratificada 80/20.

**3. Modelagem.** Comparamos três classificadores:
- **KNN:** classifica pelo voto dos vizinhos mais parecidos.
- **Árvore de Decisão:** aprende regras do tipo "se… então".
- **Naive Bayes:** um modelo probabilístico.

Os hiperparâmetros foram ajustados com `GridSearchCV` e validação cruzada de 5 folds, só no treino.

**4. Escolha do modelo, antes de olhar o teste.** Na validação cruzada, KNN (83,1%) e Árvore (82,6%) empataram:
a diferença foi menor que a variação entre os folds. A regra de desempate, definida antes de olhar o teste, foi
escolher o modelo interpretável, ou seja, a árvore.

**5. Avaliação.** Calculamos as métricas no conjunto de teste (179 passageiros), a matriz de confusão, a curva ROC e a importância das variáveis por permutação.

## Resultados no teste

| Modelo | Acurácia | Precisão | Recall | F1 | AUC |
|---|---|---|---|---|---|
| **Árvore de Decisão** | **83,2%** | **82,0%** | 72,5% | **0,769** | **0,853** |
| KNN (k = 5, Manhattan) | 79,9% | 73,9% | 73,9% | 0,739 | 0,824 |
| Naive Bayes | 78,8% | 73,1% | 71,0% | 0,721 | 0,833 |

O teste confirmou a escolha feita na validação: a árvore foi a melhor em quase todas as métricas.

| Matriz de confusão | Curva ROC |
|---|---|
| ![Matriz de confusão](figs/11_matriz_confusao.png) | ![Curva ROC](figs/12_roc.png) |

O modelo é **conservador**: ele deixa de achar mais sobreviventes (19 falsos negativos) do que aponta sobreviventes que não existiram (11 falsos positivos).
Os casos mais difíceis são os atípicos: homens que se salvaram e mulheres da 3ª classe que morreram.

## O que o modelo aprendeu

![Árvore de decisão final](figs/09_arvore.png)

A árvore tem profundidade 3 e dá para ler como um conjunto de regras:

- **A primeira pergunta é "é homem adulto?"** Para homens adultos, a chance de sobreviver fica abaixo de 50% em todos os ramos, mesmo com cabine ou tarifa alta.
- **Mulheres e crianças da 1ª e 2ª classe:** 95% sobrevivem.
- **Mulheres e crianças da 3ª classe:** o que decide é o tamanho da família. Com até 4 pessoas, 61% sobrevivem. Com 5 ou mais, só 11%.

Esse último ponto é uma **interação** que a análise de uma variável por vez não mostrava.
Na análise exploratória, crianças sobreviviam mais. Mesmo assim, o modelo dá só 11% de chance para um menino de 5 anos da 3ª classe com família grande.

A variável `Sex` aparece com importância zero, mas não porque o sexo não importa:
o título `Mr` já carrega essa informação (todo "Mr" é homem), então a árvore usa só uma das duas.

## Limitações

- A base é pequena: 891 passageiros.
- A cabine está ausente em 77% dos casos, e a idade foi preenchida em 20%.
- O padrão aprendido reflete as regras sociais de 1912 e não serve para prever outros acidentes.

## Como rodar

```bash
pip install -r requirements.txt
jupyter notebook Titanic_Survival_Prediction.ipynb   # ou: python Titanic_Survival_Prediction.py
```

O `titanic.csv` precisa estar na mesma pasta do código. O código também roda sem ajustes nestes ambientes:

- **Google Colab:** envie o `titanic.csv` junto com o notebook.
- **Kaggle:** adicione a competição *Titanic* em *Add Input*. O notebook encontra o `train.csv` sozinho.

Todos os resultados são reproduzíveis, porque a semente aleatória é fixa (42). O script `.py` salva os gráficos na pasta `figs/`.

## Arquivos

| Arquivo | O que é |
|---|---|
| `Titanic_Survival_Prediction.ipynb` | Notebook completo, já executado, com todas as tabelas e gráficos |
| `Titanic_Survival_Prediction.py` | O mesmo código em formato de script |
| `titanic.csv` | Base de dados (891 passageiros, 12 colunas) |
| `figs/` | Gráficos gerados pelo código |
| `requirements.txt` | Bibliotecas necessárias |

## Dados

[Titanic — Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) (Kaggle).
O `titanic.csv` é o `train.csv` da competição. O `test.csv` não foi usado, porque não traz a coluna `Survived`
e por isso não serve para avaliar o modelo.

**Ferramentas:** Python, pandas, NumPy, scikit-learn, matplotlib e seaborn.

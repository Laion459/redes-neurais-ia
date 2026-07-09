# Trabalho Final - Redes Neurais e Dataset Bancario

Relatorio gerado em: 09/07/2026 19:21

## 1. Objetivo

Treinar uma rede neural capaz de prever se um cliente de banco realizara um deposito a prazo (term deposit), com base no perfil e no historico de contatos. O foco principal e maximizar a precisao e, especialmente, aumentar a taxa de verdadeiros positivos.

## 2. Dataset

| Arquivo | Uso | Registros |
|---------|-----|-----------|
| `bank.csv` | Treino | 4,521 |
| `bank-full.csv` | Teste/validacao | 45,211 |

- Clientes com deposito no treino: 521 (11.52%)
- Clientes com deposito no teste: 5,289 (11.70%)

O dataset e desbalanceado: a classe positiva (cliente investiu) representa cerca de 11% dos casos.

## 3. Pre-processamento

As transformacoes foram ajustadas apenas com `bank.csv` e depois aplicadas em `bank-full.csv`.

| Tipo de atributo | Colunas | Tratamento |
|------------------|---------|------------|
| Numericos | age, balance, day, duration, campaign, pdays, previous | Normalizacao min-max para [0, 1] |
| Binarios | default, housing, loan | yes = 1, no = 0 |
| Categoricos | job, marital, education, contact, month, poutcome | One-Hot Encoding |
| Especial | pdays = -1 | Criado indicador de contato anterior + pdays normalizado quando >= 0 |

Total de atributos de entrada apos preprocessamento: **49**

## 4. Arquitetura da Rede Neural

Ambas as abordagens usam a mesma estrutura oculta:

```
Entrada (49) -> 64 neuronios (ReLU) -> 32 neuronios (ReLU) -> Saida
```

### Abordagem A - 1 neuronio binario

- Saida: 1 neuronio com sigmoide
- Funcao de perda: `BCEWithLogitsLoss` com peso maior para a classe positiva

### Abordagem B - 2 neuronios com softmax

- Saida: 2 neuronios (classe 0 = nao, classe 1 = sim)
- Funcao de perda: `CrossEntropyLoss` com pesos balanceados

## 5. Configuracao do Treinamento

| Parametro | Valor |
|-----------|-------|
| Epocas | 150 |
| Otimizador | Adam |
| Taxa de aprendizado | 0.001 |
| Tamanho do lote | 128 |
| Semente aleatoria | 42 |
| Dispositivo | CPU |

## 6. Resultados com limiar padrao (0.5)

| Abordagem | Precisao | Verd. Positivos | TP | FP | TN | FN |
|-----------|----------|-----------------|----|----|----|-----|
| 1 neuronio binario | 87.30% | 61.85% | 3271 | 3723 | 36199 | 2018 |
| 2 neuronios softmax | 88.10% | 59.03% | 3122 | 3214 | 36708 | 2167 |

- Melhor precisao geral (limiar 0.5): **2 neuronios com softmax**
- Melhor taxa de verdadeiros positivos (limiar 0.5): **1 neuronio binario (sigmoide)**

## 7. Ajuste de limiar de decisao

Por padrao, a rede classifica um cliente como "investidor" quando a probabilidade estimada e maior ou igual a **0.5**. Para aumentar os verdadeiros positivos, testamos limiares mais baixos.

Interpretacao:

- **Limiar menor** -> mais clientes previstos como investidores -> mais TP, mas tambem mais FP
- **Limiar maior** -> menos alertas falsos, porem perde-se clientes reais (mais FN)

### Abordagem A - 1 neuronio binario

| Limiar | Precisao | Verd. Positivos | TP | FP | TN | FN |
|--------|----------|-----------------|----|----|----|----|
| 0.20 | 85.46% | 66.42% | 3513 | 4798 | 35124 | 1776 |
| 0.30 | 86.17% | 64.76% | 3425 | 4387 | 35535 | 1864 |
| 0.40 | 86.76% | 63.06% | 3335 | 4033 | 35889 | 1954 |
| 0.50 | 87.30% | 61.85% | 3271 | 3723 | 36199 | 2018 |

### Abordagem B - 2 neuronios softmax

| Limiar | Precisao | Verd. Positivos | TP | FP | TN | FN |
|--------|----------|-----------------|----|----|----|----|
| 0.20 | 86.59% | 64.30% | 3401 | 4174 | 35748 | 1888 |
| 0.30 | 87.17% | 62.20% | 3290 | 3800 | 36122 | 1999 |
| 0.40 | 87.66% | 60.79% | 3215 | 3505 | 36417 | 2074 |
| 0.50 | 88.10% | 59.03% | 3122 | 3214 | 36708 | 2167 |

### Comparacao limiar 0.5 vs 0.3

| Abordagem | Limiar | Precisao | Verd. Positivos | TP |
|-----------|--------|----------|-----------------|----|
| 1 neuronio binario | 0.50 | 87.30% | 61.85% | 3271 |
| 1 neuronio binario | 0.30 | 86.17% | 64.76% | 3425 |
| 2 neuronios softmax | 0.50 | 88.10% | 59.03% | 3122 |
| 2 neuronios softmax | 0.30 | 87.17% | 62.20% | 3290 |

Com limiar **0.3**, a melhor taxa de verdadeiros positivos foi obtida por: **1 neuronio binario (sigmoide)**.

## 8. Conclusao

1. As duas saidas pedidas no trabalho foram implementadas e comparadas.
2. Com limiar 0.5, a abordagem **2 neuronios com softmax** obteve a maior precisao geral.
3. Com limiar 0.5, a abordagem **1 neuronio binario (sigmoide)** obteve a maior taxa de verdadeiros positivos.
4. Ao reduzir o limiar para 0.3, e possivel capturar mais clientes reais interessados em investir, sacrificando parte da precisao geral.
5. Para campanhas bancarias em que perder um cliente potencial e mais custoso do que contatar alguem que nao investiria, um limiar mais baixo (como 0.3) pode ser mais adequado.

## 9. Como reproduzir

```powershell
cd "Z:\LEONARDO\FACU\ia 1\m3\redes neurais\m3 redes neurais job"
python -m pip install -r requirements.txt
python treino_banco.py
```

Alternativa interativa (notebook):

```powershell
jupyter notebook trabalho_banco.ipynb
```

O script treina os modelos, imprime as metricas no terminal e regenera este arquivo `RELATORIO.md`. O notebook `trabalho_banco.ipynb` executa o mesmo fluxo com visualizacoes e tabelas.

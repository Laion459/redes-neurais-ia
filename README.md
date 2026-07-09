# redes-neurais-ia

Trabalho de **Redes Neurais** (IA 1 — M3): classificacao binaria para prever se um cliente de banco realizara um **deposito a prazo** (*term deposit*), usando o dataset [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing).

## Objetivo

Treinar e comparar duas saidas de rede neural sobre o mesmo problema, com foco em **precisao geral** e **taxa de verdadeiros positivos** (recall da classe positiva).

## Dataset

| Arquivo | Uso | Registros |
|---------|-----|-----------|
| `bank.csv` | Treino | 4.521 |
| `bank-full.csv` | Teste / validacao | 45.211 |

- Classe positiva (~11%): cliente aceitou o deposito a prazo
- Preprocessamento ajustado **somente** em `bank.csv` e reaplicado em `bank-full.csv`
- 49 atributos de entrada apos normalizacao, one-hot encoding e tratamento de `pdays = -1`

## Abordagens comparadas

Ambas usam a mesma arquitetura oculta:

```
Entrada (49) -> 64 (ReLU) -> 32 (ReLU) -> Saida
```

| Abordagem | Saida | Perda |
|-----------|-------|-------|
| A — Binaria | 1 neuronio + sigmoide | `BCEWithLogitsLoss` (peso na classe positiva) |
| B — Softmax | 2 neuronios | `CrossEntropyLoss` (classes balanceadas) |

Treinamento: **150 epocas**, Adam (`lr=0.001`), batch **128**, seed **42**.

## Resultados (limiar 0.5)

| Abordagem | Precisao | Verd. positivos |
|-----------|----------|-----------------|
| 1 neuronio binario | 87,30% | **61,85%** |
| 2 neuronios softmax | **88,10%** | 59,03% |

Com limiar **0,3**, a abordagem binaria atinge **64,76%** de verdadeiros positivos — util quando perder um cliente potencial e mais caro do que contatos extras.

Detalhes completos, matrizes de confusao e analise de limiares: [`RELATORIO.md`](RELATORIO.md).

## Estrutura do projeto

```
.
├── bank.csv              # amostra de treino (10%)
├── bank-full.csv         # dataset completo para teste
├── treino_banco.py       # script principal (treina e gera RELATORIO.md)
├── trabalho_banco.ipynb  # mesmo fluxo, interativo com graficos
├── RELATORIO.md          # relatorio gerado automaticamente
└── requirements.txt
```

## Como executar

### 1. Ambiente virtual (recomendado)

```bash
cd "m3 redes neurais job"
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

### 2. Script

```bash
python treino_banco.py
```

### 3. Notebook

```bash
jupyter notebook trabalho_banco.ipynb
```

O script imprime metricas no terminal e regenera o `RELATORIO.md`. O notebook segue o mesmo pipeline com visualizacoes.

## Dependencias

- Python 3.10+
- NumPy, Pandas, PyTorch, Matplotlib

## Autor

**Laion459** — [laion459@gmail.com](mailto:laion459@gmail.com)

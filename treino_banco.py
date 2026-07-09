"""
Trabalho Final - Redes Neurais e Dataset Bancario
Treina redes neurais para prever deposito a prazo (term deposit).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = BASE_DIR / "bank.csv"
TEST_FILE = BASE_DIR / "bank-full.csv"
RELATORIO_FILE = BASE_DIR / "RELATORIO.md"

COLUNAS_BINARIAS = ["default", "housing", "loan"]
COLUNAS_CATEGORICAS = ["job", "marital", "education", "contact", "month", "poutcome"]
COLUNAS_NUMERICAS = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
COLUNA_ALVO = "y"

EPOCAS = 150
TAMANHO_LOTE = 128
TAXA_APRENDIZADO = 0.001
SEED = 42
LIMIARES_TESTE = [0.5, 0.4, 0.3, 0.2]


@dataclass
class Metricas:
    limiar: float
    precisao: float
    taxa_verdadeiros_positivos: float
    verdadeiros_positivos: int
    falsos_positivos: int
    verdadeiros_negativos: int
    falsos_negativos: int

    def resumo(self) -> str:
        return (
            f"Limiar: {self.limiar:.2f}\n"
            f"Precisao geral: {self.precisao:.2%}\n"
            f"Taxa de verdadeiros positivos (recall): {self.taxa_verdadeiros_positivos:.2%}\n"
            f"Matriz de confusao -> TP: {self.verdadeiros_positivos}, "
            f"FP: {self.falsos_positivos}, TN: {self.verdadeiros_negativos}, "
            f"FN: {self.falsos_negativos}"
        )


@dataclass
class ResultadoAbordagem:
    nome: str
    tipo: str
    metricas_por_limiar: dict[float, Metricas]


class PreprocessadorBanco:
    """Ajusta transformacoes no treino e reaplica no conjunto completo."""

    def __init__(self) -> None:
        self.minimos: dict[str, float] = {}
        self.maximos: dict[str, float] = {}
        self.categorias: dict[str, list[str]] = {}

    def ajustar(self, dados: pd.DataFrame) -> None:
        for coluna in COLUNAS_NUMERICAS:
            valores = dados[coluna].astype(float)
            self.minimos[coluna] = float(valores.min())
            self.maximos[coluna] = float(valores.max())

        for coluna in COLUNAS_CATEGORICAS:
            self.categorias[coluna] = sorted(dados[coluna].astype(str).unique())

    def transformar(self, dados: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        partes: list[np.ndarray] = []

        for coluna in COLUNAS_NUMERICAS:
            valores = dados[coluna].astype(float).to_numpy()
            if coluna == "pdays":
                contato_anterior = (valores >= 0).astype(float)
                valores_normalizados = np.where(
                    valores < 0,
                    0.0,
                    self._normalizar(coluna, valores),
                )
                partes.append(valores_normalizados.reshape(-1, 1))
                partes.append(contato_anterior.reshape(-1, 1))
                continue

            partes.append(self._normalizar(coluna, valores).reshape(-1, 1))

        for coluna in COLUNAS_BINARIAS:
            partes.append((dados[coluna].astype(str).str.lower() == "yes").astype(float).to_numpy().reshape(-1, 1))

        for coluna in COLUNAS_CATEGORICAS:
            one_hot = pd.get_dummies(dados[coluna].astype(str), prefix=coluna)
            for categoria in self.categorias[coluna]:
                nome_coluna = f"{coluna}_{categoria}"
                if nome_coluna not in one_hot.columns:
                    one_hot[nome_coluna] = 0
            one_hot = one_hot[[f"{coluna}_{categoria}" for categoria in self.categorias[coluna]]]
            partes.append(one_hot.to_numpy(dtype=float))

        entradas = np.hstack(partes).astype(np.float32)
        saidas = (dados[COLUNA_ALVO].astype(str).str.lower() == "yes").astype(np.float32).to_numpy()
        return entradas, saidas

    def _normalizar(self, coluna: str, valores: np.ndarray) -> np.ndarray:
        minimo = self.minimos[coluna]
        maximo = self.maximos[coluna]
        if maximo == minimo:
            return np.zeros_like(valores, dtype=float)
        return (valores - minimo) / (maximo - minimo)


class RedeBinaria(nn.Module):
    """Um neuronio de saida com sigmoide implicita na funcao de perda."""

    def __init__(self, quantidade_entradas: int) -> None:
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(quantidade_entradas, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, entradas: torch.Tensor) -> torch.Tensor:
        return self.rede(entradas).squeeze(1)


class RedeSoftmax(nn.Module):
    """Dois neuronios de saida (nao / sim) com softmax na funcao de perda."""

    def __init__(self, quantidade_entradas: int) -> None:
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(quantidade_entradas, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, entradas: torch.Tensor) -> torch.Tensor:
        return self.rede(entradas)


def carregar_csv(caminho: Path) -> pd.DataFrame:
    return pd.read_csv(caminho, sep=";")


def definir_semente() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)


def calcular_metricas(reais: np.ndarray, previstos: np.ndarray, limiar: float) -> Metricas:
    reais_binarios = reais.astype(int)
    previstos_binarios = previstos.astype(int)

    tp = int(np.sum((reais_binarios == 1) & (previstos_binarios == 1)))
    fp = int(np.sum((reais_binarios == 0) & (previstos_binarios == 1)))
    tn = int(np.sum((reais_binarios == 0) & (previstos_binarios == 0)))
    fn = int(np.sum((reais_binarios == 1) & (previstos_binarios == 0)))

    total = tp + fp + tn + fn
    precisao = (tp + tn) / total if total else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    return Metricas(
        limiar=limiar,
        precisao=precisao,
        taxa_verdadeiros_positivos=recall,
        verdadeiros_positivos=tp,
        falsos_positivos=fp,
        verdadeiros_negativos=tn,
        falsos_negativos=fn,
    )


def criar_carregador(
    entradas: np.ndarray,
    saidas: np.ndarray,
    embaralhar: bool,
) -> DataLoader:
    tensores = TensorDataset(
        torch.from_numpy(entradas),
        torch.from_numpy(saidas),
    )
    return DataLoader(tensores, batch_size=TAMANHO_LOTE, shuffle=embaralhar)


def treinar_modelo(
    modelo: nn.Module,
    carregador_treino: DataLoader,
    criterio: nn.Module,
    otimizador: torch.optim.Optimizer,
    epocas: int,
) -> None:
    modelo.train()
    for epoca in range(1, epocas + 1):
        perda_total = 0.0
        for lote_entradas, lote_saidas in carregador_treino:
            otimizador.zero_grad()
            saida = modelo(lote_entradas)
            if isinstance(criterio, nn.BCEWithLogitsLoss):
                perda = criterio(saida, lote_saidas)
            else:
                perda = criterio(saida, lote_saidas.long())
            perda.backward()
            otimizador.step()
            perda_total += perda.item()

        if epoca % 30 == 0 or epoca == epocas:
            media = perda_total / len(carregador_treino)
            print(f"  Epoca {epoca:3d}/{epocas} - perda media: {media:.4f}")


@torch.no_grad()
def obter_probabilidades_binario(modelo: RedeBinaria, entradas: np.ndarray) -> np.ndarray:
    modelo.eval()
    logits = modelo(torch.from_numpy(entradas))
    return torch.sigmoid(logits).numpy()


@torch.no_grad()
def obter_probabilidades_softmax(modelo: RedeSoftmax, entradas: np.ndarray) -> np.ndarray:
    modelo.eval()
    logits = modelo(torch.from_numpy(entradas))
    probabilidades = torch.softmax(logits, dim=1).numpy()
    return probabilidades[:, 1]


def prever_com_limiar(probabilidades: np.ndarray, limiar: float) -> np.ndarray:
    return (probabilidades >= limiar).astype(int)


def avaliar_limiares(
    probabilidades: np.ndarray,
    saidas_reais: np.ndarray,
    limiares: list[float],
) -> dict[float, Metricas]:
    return {
        limiar: calcular_metricas(saidas_reais, prever_com_limiar(probabilidades, limiar), limiar)
        for limiar in limiares
    }


def treinar_abordagem(
    tipo: str,
    entradas_treino: np.ndarray,
    saidas_treino: np.ndarray,
    entradas_teste: np.ndarray,
) -> tuple[nn.Module, np.ndarray]:
    quantidade_entradas = entradas_treino.shape[1]
    carregador = criar_carregador(entradas_treino, saidas_treino, embaralhar=True)

    if tipo == "binario":
        modelo: nn.Module = RedeBinaria(quantidade_entradas)
        positivos = saidas_treino.sum()
        negativos = len(saidas_treino) - positivos
        peso_positivo = torch.tensor([negativos / max(positivos, 1.0)], dtype=torch.float32)
        criterio: nn.Module = nn.BCEWithLogitsLoss(pos_weight=peso_positivo)
        treinar_modelo(
            modelo,
            carregador,
            criterio,
            torch.optim.Adam(modelo.parameters(), lr=TAXA_APRENDIZADO),
            EPOCAS,
        )
        probabilidades = obter_probabilidades_binario(modelo, entradas_teste)
        return modelo, probabilidades

    modelo = RedeSoftmax(quantidade_entradas)
    contagem = np.bincount(saidas_treino.astype(int), minlength=2)
    pesos = torch.tensor(
        [
            len(saidas_treino) / (2.0 * max(contagem[0], 1)),
            len(saidas_treino) / (2.0 * max(contagem[1], 1)),
        ],
        dtype=torch.float32,
    )
    criterio = nn.CrossEntropyLoss(weight=pesos)
    treinar_modelo(
        modelo,
        carregador,
        criterio,
        torch.optim.Adam(modelo.parameters(), lr=TAXA_APRENDIZADO),
        EPOCAS,
    )
    probabilidades = obter_probabilidades_softmax(modelo, entradas_teste)
    return modelo, probabilidades


def formatar_percentual(valor: float) -> str:
    return f"{valor:.2%}"


def gerar_tabela_limiares(metricas_por_limiar: dict[float, Metricas]) -> str:
    linhas = [
        "| Limiar | Precisao | Verd. Positivos | TP | FP | TN | FN |",
        "|--------|----------|-----------------|----|----|----|----|",
    ]
    for limiar in sorted(metricas_por_limiar):
        metricas = metricas_por_limiar[limiar]
        linhas.append(
            f"| {limiar:.2f} | {formatar_percentual(metricas.precisao)} | "
            f"{formatar_percentual(metricas.taxa_verdadeiros_positivos)} | "
            f"{metricas.verdadeiros_positivos} | {metricas.falsos_positivos} | "
            f"{metricas.verdadeiros_negativos} | {metricas.falsos_negativos} |"
        )
    return "\n".join(linhas)


def gerar_relatorio(
    caminho: Path,
    resultados: list[ResultadoAbordagem],
    registros_treino: int,
    registros_teste: int,
    atributos_entrada: int,
    depositos_treino: int,
    depositos_teste: int,
) -> None:
    data_execucao = datetime.now().strftime("%d/%m/%Y %H:%M")
    dispositivo = "CUDA" if torch.cuda.is_available() else "CPU"

    metricas_05 = {
        resultado.nome: resultado.metricas_por_limiar[0.5]
        for resultado in resultados
    }
    metricas_03 = {
        resultado.nome: resultado.metricas_por_limiar[0.3]
        for resultado in resultados
    }

    melhor_precisao_05 = max(metricas_05, key=lambda nome: metricas_05[nome].precisao)
    melhor_recall_05 = max(metricas_05, key=lambda nome: metricas_05[nome].taxa_verdadeiros_positivos)
    melhor_recall_03 = max(metricas_03, key=lambda nome: metricas_03[nome].taxa_verdadeiros_positivos)

    conteudo = f"""# Trabalho Final - Redes Neurais e Dataset Bancario

Relatorio gerado em: {data_execucao}

## 1. Objetivo

Treinar uma rede neural capaz de prever se um cliente de banco realizara um deposito a prazo (term deposit), com base no perfil e no historico de contatos. O foco principal e maximizar a precisao e, especialmente, aumentar a taxa de verdadeiros positivos.

## 2. Dataset

| Arquivo | Uso | Registros |
|---------|-----|-----------|
| `bank.csv` | Treino | {registros_treino:,} |
| `bank-full.csv` | Teste/validacao | {registros_teste:,} |

- Clientes com deposito no treino: {depositos_treino:,} ({depositos_treino / registros_treino:.2%})
- Clientes com deposito no teste: {depositos_teste:,} ({depositos_teste / registros_teste:.2%})

O dataset e desbalanceado: a classe positiva (cliente investiu) representa cerca de 11% dos casos.

## 3. Pre-processamento

As transformacoes foram ajustadas apenas com `bank.csv` e depois aplicadas em `bank-full.csv`.

| Tipo de atributo | Colunas | Tratamento |
|------------------|---------|------------|
| Numericos | age, balance, day, duration, campaign, pdays, previous | Normalizacao min-max para [0, 1] |
| Binarios | default, housing, loan | yes = 1, no = 0 |
| Categoricos | job, marital, education, contact, month, poutcome | One-Hot Encoding |
| Especial | pdays = -1 | Criado indicador de contato anterior + pdays normalizado quando >= 0 |

Total de atributos de entrada apos preprocessamento: **{atributos_entrada}**

## 4. Arquitetura da Rede Neural

Ambas as abordagens usam a mesma estrutura oculta:

```
Entrada ({atributos_entrada}) -> 64 neuronios (ReLU) -> 32 neuronios (ReLU) -> Saida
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
| Epocas | {EPOCAS} |
| Otimizador | Adam |
| Taxa de aprendizado | {TAXA_APRENDIZADO} |
| Tamanho do lote | {TAMANHO_LOTE} |
| Semente aleatoria | {SEED} |
| Dispositivo | {dispositivo} |

## 6. Resultados com limiar padrao (0.5)

| Abordagem | Precisao | Verd. Positivos | TP | FP | TN | FN |
|-----------|----------|-----------------|----|----|----|-----|
| 1 neuronio binario | {formatar_percentual(metricas_05[resultados[0].nome].precisao)} | {formatar_percentual(metricas_05[resultados[0].nome].taxa_verdadeiros_positivos)} | {metricas_05[resultados[0].nome].verdadeiros_positivos} | {metricas_05[resultados[0].nome].falsos_positivos} | {metricas_05[resultados[0].nome].verdadeiros_negativos} | {metricas_05[resultados[0].nome].falsos_negativos} |
| 2 neuronios softmax | {formatar_percentual(metricas_05[resultados[1].nome].precisao)} | {formatar_percentual(metricas_05[resultados[1].nome].taxa_verdadeiros_positivos)} | {metricas_05[resultados[1].nome].verdadeiros_positivos} | {metricas_05[resultados[1].nome].falsos_positivos} | {metricas_05[resultados[1].nome].verdadeiros_negativos} | {metricas_05[resultados[1].nome].falsos_negativos} |

- Melhor precisao geral (limiar 0.5): **{melhor_precisao_05}**
- Melhor taxa de verdadeiros positivos (limiar 0.5): **{melhor_recall_05}**

## 7. Ajuste de limiar de decisao

Por padrao, a rede classifica um cliente como "investidor" quando a probabilidade estimada e maior ou igual a **0.5**. Para aumentar os verdadeiros positivos, testamos limiares mais baixos.

Interpretacao:

- **Limiar menor** -> mais clientes previstos como investidores -> mais TP, mas tambem mais FP
- **Limiar maior** -> menos alertas falsos, porem perde-se clientes reais (mais FN)

### Abordagem A - 1 neuronio binario

{gerar_tabela_limiares(resultados[0].metricas_por_limiar)}

### Abordagem B - 2 neuronios softmax

{gerar_tabela_limiares(resultados[1].metricas_por_limiar)}

### Comparacao limiar 0.5 vs 0.3

| Abordagem | Limiar | Precisao | Verd. Positivos | TP |
|-----------|--------|----------|-----------------|----|
| 1 neuronio binario | 0.50 | {formatar_percentual(metricas_05[resultados[0].nome].precisao)} | {formatar_percentual(metricas_05[resultados[0].nome].taxa_verdadeiros_positivos)} | {metricas_05[resultados[0].nome].verdadeiros_positivos} |
| 1 neuronio binario | 0.30 | {formatar_percentual(metricas_03[resultados[0].nome].precisao)} | {formatar_percentual(metricas_03[resultados[0].nome].taxa_verdadeiros_positivos)} | {metricas_03[resultados[0].nome].verdadeiros_positivos} |
| 2 neuronios softmax | 0.50 | {formatar_percentual(metricas_05[resultados[1].nome].precisao)} | {formatar_percentual(metricas_05[resultados[1].nome].taxa_verdadeiros_positivos)} | {metricas_05[resultados[1].nome].verdadeiros_positivos} |
| 2 neuronios softmax | 0.30 | {formatar_percentual(metricas_03[resultados[1].nome].precisao)} | {formatar_percentual(metricas_03[resultados[1].nome].taxa_verdadeiros_positivos)} | {metricas_03[resultados[1].nome].verdadeiros_positivos} |

Com limiar **0.3**, a melhor taxa de verdadeiros positivos foi obtida por: **{melhor_recall_03}**.

## 8. Conclusao

1. As duas saidas pedidas no trabalho foram implementadas e comparadas.
2. Com limiar 0.5, a abordagem **{melhor_precisao_05}** obteve a maior precisao geral.
3. Com limiar 0.5, a abordagem **{melhor_recall_05}** obteve a maior taxa de verdadeiros positivos.
4. Ao reduzir o limiar para 0.3, e possivel capturar mais clientes reais interessados em investir, sacrificando parte da precisao geral.
5. Para campanhas bancarias em que perder um cliente potencial e mais custoso do que contatar alguem que nao investiria, um limiar mais baixo (como 0.3) pode ser mais adequado.

## 9. Como reproduzir

```powershell
cd "Z:\\LEONARDO\\FACU\\ia 1\\m3\\redes neurais\\m3 redes neurais job"
python -m pip install -r requirements.txt
python treino_banco.py
```

Alternativa interativa (notebook):

```powershell
jupyter notebook trabalho_banco.ipynb
```

O script treina os modelos, imprime as metricas no terminal e regenera este arquivo `RELATORIO.md`. O notebook `trabalho_banco.ipynb` executa o mesmo fluxo com visualizacoes e tabelas.
"""

    caminho.write_text(conteudo, encoding="utf-8")


def main() -> None:
    definir_semente()
    dispositivo_info = "CUDA" if torch.cuda.is_available() else "CPU"
    print("Trabalho Final - Rede Neural para Deposito Bancario")
    print(f"Dispositivo PyTorch: {dispositivo_info}")
    print(f"Treino: {TRAIN_FILE.name} | Teste: {TEST_FILE.name}")

    dados_treino = carregar_csv(TRAIN_FILE)
    dados_teste = carregar_csv(TEST_FILE)

    preprocessador = PreprocessadorBanco()
    preprocessador.ajustar(dados_treino)

    entradas_treino, saidas_treino = preprocessador.transformar(dados_treino)
    entradas_teste, saidas_teste = preprocessador.transformar(dados_teste)

    print(f"\nRegistros de treino: {len(dados_treino)}")
    print(f"Registros de teste: {len(dados_teste)}")
    print(f"Atributos de entrada apos preprocessamento: {entradas_treino.shape[1]}")
    print(f"Clientes com deposito no treino: {int(saidas_treino.sum())} ({saidas_treino.mean():.2%})")
    print(f"Clientes com deposito no teste: {int(saidas_teste.sum())} ({saidas_teste.mean():.2%})")

    configuracoes = [
        ("1 neuronio binario (sigmoide)", "binario"),
        ("2 neuronios com softmax", "softmax"),
    ]
    resultados: list[ResultadoAbordagem] = []

    for nome, tipo in configuracoes:
        print(f"\n{'=' * 70}")
        print(f"Abordagem: {nome}")
        print("=" * 70)

        _, probabilidades = treinar_abordagem(
            tipo,
            entradas_treino,
            saidas_treino,
            entradas_teste,
        )
        metricas_por_limiar = avaliar_limiares(probabilidades, saidas_teste, LIMIARES_TESTE)
        resultados.append(ResultadoAbordagem(nome=nome, tipo=tipo, metricas_por_limiar=metricas_por_limiar))

        print("\nResultados por limiar:")
        for limiar in LIMIARES_TESTE:
            print(f"\n  [{limiar:.2f}]")
            print("  " + metricas_por_limiar[limiar].resumo().replace("\n", "\n  "))

    print(f"\n{'=' * 70}")
    print("Comparacao final (limiar 0.5 vs 0.3)")
    print("=" * 70)
    print(f"{'Abordagem':<30} {'Limiar':>8} {'Precisao':>12} {'Verd. Pos.':>12}")
    print("-" * 70)
    for resultado in resultados:
        for limiar in [0.5, 0.3]:
            metricas = resultado.metricas_por_limiar[limiar]
            print(
                f"{resultado.nome:<30} {limiar:>8.2f} "
                f"{metricas.precisao:>11.2%} {metricas.taxa_verdadeiros_positivos:>11.2%}"
            )

    gerar_relatorio(
        RELATORIO_FILE,
        resultados,
        registros_treino=len(dados_treino),
        registros_teste=len(dados_teste),
        atributos_entrada=entradas_treino.shape[1],
        depositos_treino=int(saidas_treino.sum()),
        depositos_teste=int(saidas_teste.sum()),
    )
    print(f"\nRelatorio salvo em: {RELATORIO_FILE}")


if __name__ == "__main__":
    main()

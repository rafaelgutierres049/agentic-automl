# AgenticML

[English](README.md) | **Português**

> Sistema de AutoML explicável: seis agentes LLM orquestrados com LangGraph recebem um dataset tabular e um pedido em linguagem natural e devolvem um modelo treinado, previsões e um relatório em português. No benchmark contra o FLAML (holdout isolado, 10 sementes), o desempenho fica estatisticamente equivalente. O diferencial está na explicabilidade: cada decisão do pipeline vem justificada em linguagem natural.

**TCC — MBA em Data Science e Analytics**
Autor: Rafael Ponte Gutierres

---

## Visão geral

O usuário envia um arquivo (CSV/Excel) e uma frase como *"Prever se o cliente vai cancelar o contrato"*. O AgenticML:

1. inspeciona e diagnostica os dados,
2. decide e **executa** as transformações de features, justificando cada uma,
3. infere o tipo de problema a partir do prompt e dos dados,
4. compara algoritmos candidatos com validação cruzada e treina o vencedor,
5. gera previsões e um relatório em duas versões: **técnica** e **acessível**.

O LLM planeja e explica. Toda a parte numérica (detecção de problemas, transformações, treino, métricas) é executada por código determinístico (pandas/scikit-learn/XGBoost), o que mantém os experimentos reprodutíveis.

---

## Arquitetura

### Fluxo LangGraph

```mermaid
flowchart TD
    IN([Dataset + prompt]) --> A1
    A1[1 · Ingestão e Inspeção] --> A2
    A2[2 · Diagnóstico de Qualidade] --> A3
    A3[3 · Feature Engineering] --> A4
    A4[4 · Interpretação de Linguagem Natural] --> A5
    A5[5 · Seleção e Treinamento] --> A6
    A6[6 · Previsão e Explicação] --> OUT([Modelo .joblib + relatório + previsões])

    A1 -. erro crítico .-> E6
    A2 -. severidade high .-> E6
    A3 -. erro .-> E6
    A4 -. tipo não identificado .-> E6
    E6[6 · Modo erro] --> ERR([Mensagem de erro explicada])
```

- Os agentes compartilham um único `AgenticMLState` ([core/state.py](core/state.py)); cada um lê o que os anteriores produziram e acrescenta a sua parte.
- Após os agentes 1 a 4, um roteador condicional ([core/graph.py](core/graph.py)) verifica `status == "error"`. Em caso de erro, o fluxo pula direto para o Agente 6 em **modo erro** (curto-circuito, spec §7.2). O Agente 5 sinaliza falha pelo mesmo `status`, e o Agente 6 a trata.
- O LLM é configurável via `PRIMARY_LLM` (GPT-4o ou Claude Sonnet), com `temperature=0.0` ([core/llm.py](core/llm.py)).

### Os 6 agentes

| # | Agente | O que faz | Papel do LLM | Curto-circuito |
|---|--------|-----------|--------------|----------------|
| 1 | **Ingestão e Inspeção** ([agent1](agents/agent1_ingestion.py)) | Lê o arquivo, detecta encoding, tipos, distribuições e valores ausentes; sanitiza o conteúdo das células | — (programático) | Arquivo vazio, corrompido ou ilegível; dataset com uma só coluna |
| 2 | **Diagnóstico de Qualidade** ([agent2](agents/agent2_quality.py)) | Detectores determinísticos: `missing_values`, `class_imbalance`, `high_correlation`, `duplicate_rows`, `constant_columns`, `overfitting_risk` | Redige os alertas em português e aponta riscos semânticos (leakage pelo nome da coluna, viés em variáveis demográficas) | Qualquer issue com severidade `high` |
| 3 | **Feature Engineering** ([agent3](agents/agent3_features.py)) | Executa imputação, encoding (label/one-hot) e normalização com scikit-learn; guarda os `fitted_params` para reaplicar em novos dados | Planeja as transformações e justifica cada uma | Erro de execução |
| 4 | **Interpretação de Linguagem Natural** ([agent4](agents/agent4_interpretation.py)) | Infere o tipo de problema: classificação, regressão, clustering, série temporal ou detecção de anomalias | Classifica o pedido do usuário com justificativa; registra `diverged_from_user` se discordar da dica dada | Prompt vago ou tipo sem confiança suficiente |
| 5 | **Seleção e Treinamento** ([agent5](agents/agent5_training.py)) | Compara candidatos (ex.: Logistic Regression, Random Forest, XGBoost, SVM) com CV 5-fold e `RandomizedSearchCV` leve (10 iterações por candidato); treina o vencedor | — (100% programático) | Nenhum candidato atinge o mínimo (F1 < 0,30 ou R² < 0) |
| 6 | **Previsão e Explicação** ([agent6](agents/agent6_explanation.py)) | Gera previsões (JSON/CSV), importâncias de features e o relatório final; valida o schema dos dados de previsão | Escreve as explicações técnica e acessível, citando as decisões de todos os agentes | Schema dos dados de previsão diferente do treino |

**Segurança:** o conteúdo das células nunca é enviado ao LLM, apenas nomes de colunas, tipos e estatísticas agregadas. Isso evita prompt injection pelo dataset e vazamento de dados.

**Modo fallback:** sem chave de API, cada agente tem um caminho determinístico (heurística de tipos no Agente 3, keyword matching no 4, templates no 6). O sistema funciona de ponta a ponta sem LLM.

---

## Benchmark: AgenticML vs FLAML

### Protocolo

| Item | Configuração |
|------|--------------|
| Datasets | Iris (multiclasse), Titanic (binária), California Housing (regressão, amostra de 1.000 linhas) |
| Métrica | F1-weighted (classificação), R² (regressão) |
| Partição | Holdout isolado 80/20 estratificado; **a mesma partição** para os dois sistemas ([`flaml_splits/`](notebooks/experiments/flaml_splits/)) |
| Repetições | 10 sementes (0–9) por dataset |
| FLAML | `time_budget = 240 s` por execução |
| AgenticML | GPT-4o, `temperature = 0.0` |
| Teste estatístico | Wilcoxon pareado + t pareado sobre as 10 sementes |

A métrica reportada é sempre a do holdout, nunca o score de CV usado para escolher o modelo.

### Resultados (média ± desvio-padrão, n = 10)

| Dataset | Métrica | AgenticML | FLAML | Δ (AgenticML − FLAML) | Wilcoxon *p* | t pareado *p* |
|---------|---------|-----------|-------|-----------------------|--------------|---------------|
| Iris | F1-weighted | 0,9599 ± 0,0410 | 0,9599 ± 0,0212 | +0,0000 | 0,711 | 0,999 |
| Titanic | F1-weighted | 0,8305 ± 0,0268 | 0,8304 ± 0,0185 | +0,0001 | 0,922 | 0,989 |
| California Housing | R² | 0,7554 ± 0,0250 | 0,7602 ± 0,0322 | −0,0048 | 0,432 | 0,332 |

RMSE médio no California Housing: AgenticML 0,574 · FLAML 0,568.

**Nenhuma diferença é estatisticamente significativa.** Nos três datasets o AgenticML alcança o mesmo desempenho preditivo do FLAML. A variância entre sementes é um pouco maior no Iris e no Titanic.

![AgenticML vs FLAML — média e IC 95%](notebooks/experiments/comparacao_multiseed.png)

![Dispersão por semente](notebooks/experiments/dispersao_multiseed.png)

### Tempo de execução

| Dataset | AgenticML (pipeline completo) | FLAML (`time_budget` configurado) |
|---------|-------------------------------|---------------------|
| Iris | 15,9 ± 2,7 s | 240 s |
| Titanic | 27,4 ± 16,0 s | 240 s |
| California Housing | 16,2 ± 1,6 s | 240 s |

O tempo do AgenticML inclui as chamadas ao LLM e a geração do relatório. Os 240 s do FLAML são **uma escolha de configuração**, não o tempo de que ele precisa: o FLAML sempre usa todo o `time_budget` que recebe. Em testes exploratórios com budgets menores, próximos do tempo do AgenticML, o FLAML chegou a um desempenho semelhante. **O tempo de execução, portanto, não diferencia os dois sistemas.** O que o AgenticML acrescenta é a explicabilidade, não velocidade.

### Modelos escolhidos

| Dataset | AgenticML | FLAML |
|---------|-----------|-------|
| Iris | SVM (5), Logistic Regression (4), XGBoost (1) | `lrl1` (6), `rf` (2), `extra_tree` (1), `xgboost` (1) |
| Titanic | XGBoost (6), Random Forest (3), SVM (1) | `lgbm` (5), `xgboost` (4), `xgb_limitdepth` (1) |
| California Housing | XGBoost (10) | `lgbm` (7), `xgboost` (3) |

### Gap de otimismo (CV − holdout) do AgenticML

| Dataset | Score CV (seleção) | Gap médio |
|---------|--------------------|-----------|
| Iris | 0,9749 | +0,015 |
| Titanic | 0,8258 | −0,005 |
| California Housing | 0,7263 | −0,029 |

O gap próximo de zero indica que o score de CV usado na seleção não superestima o desempenho real.

### Nota metodológica

- Uma análise exploratória inicial (1 execução por dataset, sem holdout isolado) sugeria vantagem do AgenticML. Essa vantagem **não se sustentou** no protocolo acima e foi descartada. Os números desta seção são os únicos válidos.
- A spec previa o **Auto-sklearn** como baseline. Ele só roda em Linux, por isso foi substituído pelo **FLAML**, que é multiplataforma e também é um AutoML consolidado.
- Os dados brutos estão em [`agenticml_multiseed_results.csv`](notebooks/experiments/agenticml_multiseed_results.csv) e [`flaml_multiseed_results.csv`](notebooks/experiments/flaml_multiseed_results.csv). O harness de avaliação fica em [`tcc_eval.py`](notebooks/experiments/tcc_eval.py).

### Conclusão

O AgenticML iguala um AutoML tradicional em desempenho preditivo. O ganho dele está em outro lugar: o usuário descreve o problema em linguagem natural, cada decisão do pipeline (diagnóstico, transformações, escolha de modelo) vem justificada em português e o relatório final sai em duas linguagens, técnica e acessível.

---

## Stack

- **Python 3.11**
- **LangGraph + LangChain**: orquestração dos agentes
- **GPT-4o (OpenAI) / Claude Sonnet (Anthropic)**: LLMs
- **FastAPI**: API REST
- **pandas, scikit-learn, XGBoost, imbalanced-learn**: dados e treinamento
- **FLAML, SciPy**: baseline e testes estatísticos (avaliação do TCC)

---

## Instalação

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**macOS:** o XGBoost requer `brew install libomp`.

Configure as chaves de API em `.env` (copie de `.env.example`):

```bash
cp .env.example .env
# Edite .env com suas chaves
```

---

## Uso

### API REST

```bash
uvicorn main:app --reload
```

**POST /api/v1/analyze**: executa o pipeline completo.
```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -F "dataset=@meu_dataset.csv" \
  -F "prompt=Prever se o cliente vai cancelar o contrato"
```

**POST /api/v1/predict**: gera previsões com um modelo já treinado.
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "prediction_data=@novos_dados.csv" \
  -F "pipeline_artifact=@pipeline.joblib"
```

O campo `pipeline_artifact_url` da resposta do `/analyze` aponta para `GET /api/v1/artifact/{token}`, que devolve o arquivo `.joblib` diretamente como download. Basta salvá-lo e enviar ao `/predict`.

### Notebooks (TCC)

```bash
jupyter lab
```

Abra os notebooks em `notebooks/experiments/`:

| Notebook | Conteúdo |
|----------|----------|
| `01_iris_classification.ipynb` | Iris: classificação multiclasse |
| `02_titanic_classification.ipynb` | Titanic: classificação binária |
| `03_california_housing_regression.ipynb` | California Housing: regressão |
| `05_comparacao_final_tcc.ipynb` | Benchmark multi-seed contra o FLAML e testes estatísticos |

---

## Estrutura do projeto

```
agenticml/
├── agents/            # Os 6 agentes (agent1_ingestion.py … agent6_explanation.py)
├── core/              # State, grafo LangGraph, config e factory de LLM
├── api/routes/        # Endpoints /analyze e /predict
├── notebooks/experiments/  # Experimentos, benchmark e resultados do TCC
├── main.py            # Entry point FastAPI
└── agenticml_spec.md  # Especificação do sistema (fonte da verdade)
```

---

## Spec

A especificação completa está em [`agenticml_spec.md`](agenticml_spec.md).
Em qualquer conflito entre instrução e spec, **a spec prevalece**.

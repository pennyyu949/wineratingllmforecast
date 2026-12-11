# Wine rating LLM forecast

Code for projecting expert wine ratings under three emission pathways (SSP1-2.6, SSP2-4.5, SSP5-8.5). The public package is the four-stage forecast pipeline.

## Pipeline

```text
region × variety
    │
    ▼
src/structurer        yearly ratings, growing-season climate, trends, data-quality flag
    │
    ▼
src/quality_check     experiment eligibility (before the forecast)
    │
    ▼
src/retriever         variety / context / geosim / envsim passages
    │
    ▼
src/meteorologist     one LLM forecast per SSP, with proof and reasoning
    │
    ▼
src/quality_check     JSON schema, mechanistic reasoning, understanding rubric
```

| Package | Implementation |
|---|---|
| `structurer` | `wineclimate/agents/structurer_core.py` |
| `retriever` | `wineclimate/rag/` |
| `meteorologist` | `wineclimate/agents/meteorologist_core.py`, `models/` |
| `quality_check` | `wineclimate/rag/data_quality.py`, `wineclimate/experiment/slice_eligibility.py`, `models/validation.py`, `wineclimate/experiment/understanding.py` |

Shared code stays importable from the repository root: `wineclimate`, `models`, `utils`, `config`, and `data`.

## Install

Python 3.10 or 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in the environment, or in a local `.env`.

## Run one forecast

```bash
python -m wineclimate.cli.predict --local \
  --country US --province Oregon --variety "Pinot Noir" \
  --ssps ssp126 ssp245 ssp585
```

Climate and review tables are read from local paths in `wineclimate/data/world/paths.py`.

## Data availability

Historical wine ratings were obtained from the publicly available Wine Enthusiast dataset:

<https://www.kaggle.com/datasets/christopheiv/winemagdata130k>

Climate data were obtained from the NASA Earth Exchange Global Daily Downscaled Projections (NEX-GDDP-CMIP6) archive using the ACCESS-CM2 model:

<https://nex-gddp-cmip6.s3.us-west-2.amazonaws.com/index.html#NEX-GDDP-CMIP6/ACCESS-CM2/>

Additional expert ratings for the 2024–2025 vintages were collected from publicly accessible Wine Enthusiast review pages:

<https://www.wineenthusiast.com/>

Further information on data acquisition, preprocessing and access restrictions is provided in [`data/README.md`](data/README.md).

## Layout

```text
src/structurer/        Stage 1 public API
src/retriever/         Stage 2 public API
src/meteorologist/     Stage 3 public API
src/quality_check/     eligibility, schema, and reasoning checks
wineclimate/           pipeline implementation
models/                prompts, LLM client, output validation
config.py              scenario ids, rating scale, RAG settings
data/README.md         sources, preprocessing, and access restrictions
requirements.txt       Python dependencies
```

# Wine rating LLM forecast

Code for projecting expert wine ratings under three emission pathways (SSP1-2.6, SSP2-4.5, SSP5-8.5). The public package is the four-stage forecast pipeline. Climate tables, review tables, API keys, and generated figures are not in this repository.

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
pip install -e ".[llm,dev]"
```

Set `OPENAI_API_KEY` in the environment, or in a local `.env`. That file stays on this machine.

`requirements.txt` is the forecast runtime (data handling, retrieval, OpenAI client, API service). Optional extras in `pyproject.toml`:

| Extra | Use |
|---|---|
| `llm` | OpenAI-compatible client |
| `services` | FastAPI apps under `services/` |
| `dev` | pytest |
| `dashboard` | maps and the local Streamlit viewer |
| `neural-rag` | sentence-transformer embeddings (default retrieval is TF-IDF) |

## Run one forecast

Climate and review tables are loaded from local paths (see `wineclimate/data/world/paths.py`). They are not distributed here.

```bash
# In-process. Does not start the HTTP services.
python -m wineclimate.cli.predict --local \
  --country US --province Oregon --variety "Pinot Noir" \
  --ssps ssp126 ssp245 ssp585

# Library entry points
python -c "import sys; sys.path[:0]=['src','.']; from structurer import run_structurer; print(run_structurer('US','Oregon','Pinot Noir'))"
```

HTTP services, if you install the `services` extra:

```bash
docker compose up --build
```

The compose file reads `.env` from the working directory. That file stays local.

## What is not in this repository

- `.env` and any API keys
- Wine review tables, climate CSV/NetCDF extracts, and the RAG index
- Forecast artifacts, figures, and numerical result tables
- Browser scrapers for review websites

Build a local climate table and a retrieval index before running a forecast. `RAG_EMBED_KIND=tfidf` avoids a PyTorch install.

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
services/              optional HTTP wrappers
config.py              scenario ids, rating scale, RAG settings
data/README.md         sources, preprocessing, and access restrictions
```

## Tests

```bash
pytest tests/test_public_pipeline.py tests/test_meteorologist_reasoning.py -q
```

Tests that read local climate tables or saved artifacts are expected to skip or fail on a fresh clone.

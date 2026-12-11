# RAG literature corpus (A1)

External evidence for Meteorologist `proof` and RAG retrieval. The main experiment is **future rating forecast (2020–2080)** — prefer literature that projects **2020+** horizons (SSP/RCP, 2020–2080, adaptation under climate change), not only historical vintage studies.

## Layout (under `datasets/rag_corpus/`, gitignored)

```text
datasets/rag_corpus/
  manifest.yaml          # index of all ingested papers
  vintage/*.md           # inter-annual / vintage quality
  regional/<Country>/*.md
```

## A1 — Google Scholar ingest

```bash
pip install scholarly pyyaml

# SSP / CMIP6 climate scenarios (SSP126, SSP245, SSP585) for viticulture
python scripts/literature_scholar_ingest.py --preset ssp_climate --max-results 12

# Recommended — future projection / forecast focus (horizon 2020+ in abstract)
python scripts/literature_scholar_ingest.py --preset future_forecast --max-results 15

# Regional future studies — add country/province to the search query
python scripts/literature_scholar_ingest.py --preset regional \\
  --country France --province Bordeaux --variety "Cabernet Sauvignon" --max-results 12

# Historical vintage-only corpus (optional; use --allow-historical on other presets)
python scripts/literature_scholar_ingest.py --preset vintage --max-results 15

# Custom keywords
python scripts/literature_scholar_ingest.py \\
  --query "wine vintage heat wave quality Europe" \\
  --category vintage --min-citations 30

# Dry-run (no files written)
python scripts/literature_scholar_ingest.py --preset vintage --dry-run

# Rebuild vector index
python scripts/build_rag_index.py --rebuild
```

### Quality filters (default)

- Minimum citation count (`--min-citations`; preset-specific default)
- Publication year ≥ `--year-min` (default **2015** for `future_forecast` / `regional`; **1995** for `vintage`)
- Title/abstract must mention wine/grape/viticulture-related terms (override: `--allow-non-wine`)
- **Future horizon (default on):** title/abstract must cite **2020+** forecast years and/or forward-looking terms (SSP, projection, forecast, adaptation under climate change). Disable with `--allow-historical`.
- Accepted papers are tagged `future_forecast` in the manifest; RAG retrieval boosts these chunks.
- **Candidate journals:** Ingest runs the base query plus one Scholar pass per journal in `wineclimate/rag/literature_journals.py` (Food Chemistry, wine/viticulture journals, Climatic Change, **Nature** portfolio: Nature, Nature Climate Change, Nature Food, Nature Communications, Scientific Reports, npj Climate and Atmospheric Science). Add more with `--journal NAME`; disable all journal passes with `--no-journal-search`. Matching venues are tagged `candidate_journal` and boosted at retrieval.
- Abstract length ≥ 80 characters; ingest also tries **Crossref** and **Semantic Scholar** when Scholar returns a truncated snippet

### Fix truncated abstracts in existing `.md` files

Scholar often returns a ~150-character snippet (sometimes two fragments merged). Re-fetch full text:

```bash
python scripts/literature_refresh_abstracts.py --only-truncated
python scripts/literature_refresh_abstracts.py --clean-html-only   # strip HTML entities in abstracts
python scripts/build_rag_index.py --rebuild
```

Some DOIs (e.g. older *Climatic Change* articles) have no abstract in Crossref/OpenAlex; paste the abstract manually into the `.md` file if refresh cannot lengthen it.

### Scholar rate limits

Google Scholar may block automated access. If searches fail or return empty:

- Increase `--sleep` (default 2.5s)
- Retry later or use a smaller `--max-results`
- Manually add a `.md` file + manifest entry (see `manifest.example.yaml`)

## Citing in Meteorologist output

Retrieved passages use ids like `lit:vintage:smith2012:bordeaux_climate`.

In `proof.claims[].evidence`:

```json
{"type": "retrieval", "ref": "lit:regional:vanleeuwen2004:climate_bordeaux"}
```

## Manifest

Copy [`manifest.example.yaml`](manifest.example.yaml) to `datasets/rag_corpus/manifest.yaml` when adding papers by hand.

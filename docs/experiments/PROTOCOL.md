# Experiment Protocol

This protocol defines the minimum checks before using a Meteorologist run in the
main red-wine climate experiment.

## Scope

- World WineMag validate slices only: `country / province / variety` with enough
  historical samples after red-wine filtering.
- Red-wine quality projections on the WineMag 0-100 scale.
- Forecast years: **2017, 2018, 2019, 2020, 2030, 2040, 2050, 2060, 2070, 2080**. For **each** year and
  **each** SSP, Meteorologist outputs an LLM **predicted_rating** (plus
  `growth_suitability`, per-year `reasoning`, `proof`) — including near-term CSV years on the
  same footing as later decades (not a statistically interpolated rating).
- Climate forcings for the prompt: **2017–2080** from `region_climate_future_{ssp}.csv`
  (see `years_required_in_future_csv()` / `wineclimate/data/world/forecast_climate.py`).
  If a knot year is missing for a province, `climate_for_target_years()` may fall back to
  history→knot interpolation for years before the first available CSV year.
- Climate inputs include historical and future growing-season temperature,
  precipitation, rsds, huss, wind where available, rating history, sample counts,
  RAG passages, and Jones maturity context.
- Slice geography: province centroid **`lat` / `lon`** and **`alt_m`** (elevation in m from
  OpenTopoData SRTM 30m via `get_elevation_m`, province table fallback). Artifacts expose
  top-level **`geo`** plus `structurer.region` / `structurer.terroir` (see
  [`ARCHITECTURE.md`](../ARCHITECTURE.md) §3).
- The experiment does **not** observe acidity, pH, Brix/sugar, alcohol, tannin,
  anthocyanin, or phenolic measurements. These terms may appear only as
  inferred mechanisms or risks from climate evidence.

## Holdout ratings (2017–2020)

The bundled Kaggle `winemag-data-130k-v2.csv` has **almost no 2017+ reviews** (vintage
parsed from `title` ends around 2017). **Near-term validation** therefore needs **new
WineMag reviews** (crawl or a newer dump), not only the static 130k file.

| Step | Command |
|------|---------|
| List validate slices to target | `python scripts/winemag_scrape_holdout.py --print-targets` |
| List directed search URLs (pair × year) | `python scripts/winemag_scrape_holdout.py --print-targets --print-urls --limit 10` |
| **Slice catalog (unified)** | `load_validate_catalog()` = N≥100 + data-quality gate (dashboard, batch, holdout ingest). Statistical-only audit: `load_statistical_validate_catalog()`. |
| **Playwright holdout scrape** | Same experiment catalog; default **only slices with no 2017–2020 rows yet** (`load_holdout_scrape_targets`). Use `--all-experiment-slices` to re-scrape all. |
| **Playwright: directed search** | `python scripts/winemag_fetch_holdout_playwright.py --validate-pairs --years 2017 2018 2019 2020` |
| France (11 slices × 4 years) | `… --validate-pairs --countries France --no-resume` — **do not** pass `--country-facet` (country-only search misses province×variety slices) |
| Pilot (few countries) | `… --validate-pairs --countries US France --pair-limit 10 --max-reviews 5` |
| One slice (e.g. CA Cab) | `… --countries US --provinces California --varieties "Cabernet Sauvignon"` — `pair_limit` alone is A→Z (Barbera first) |
| White varieties (Torrontés) | **Skipped by default** on holdout scrape; use `--include-white-varieties` only if needed |
| Crawl locally (Scrapy; respect site ToS) | [activatedgeek/winemag-dataset](https://github.com/activatedgeek/winemag-dataset) → export CSV |
| Ingest + join SSP climate (2017–2020 knots) | `python scripts/winemag_ingest_holdout.py --input datasets/world/winemag_scraped_holdout_raw.csv` |
| Merge into historical CSV | `ingest_holdout.py --append-historical` or `append_holdout_scrape_to_merged.py` → `..._with_holdout.csv` |

**Vintage policy (all countries):** `title_with_search_year` in `wineclimate/winemag/holdout.py` keeps the
vintage embedded in the review **title** when present; the search JSON filename year is used only when the
title has no year. Rows outside **2017–2020** are dropped at ingest (`filter_holdout_prepared`) — wrong-vintage
search hits are **not** relabeled to the query year. Audit / rebuild:

```bash
python scripts/audit_holdout_vintage_policy.py --write-country-csvs --write-report outputs/analysis/holdout_vintage_audit.json
python scripts/audit_holdout_vintage_policy.py --rebuild-merged --write-country-csvs   # refresh *_with_holdout from base historical
```

Outputs:

- `winemag_dashboard_filtered_rows_with_climate_{ssp}_with_holdout.csv` — canonical holdout merge;
  `load_historical_climate()` uses this when present (env `WINEMAG_USE_HOLDOUT_HISTORICAL=1`).
- Incremental scrape: `scripts/append_holdout_scrape_to_merged.py` (appends onto existing `*_with_holdout`, does not drop prior US rows).
- Use `--append-inplace` only to overwrite the base historical file (discouraged).

After ingest, re-run `predict` / `batch` for slices with new `yearly_series` points, then
compare LLM `predicted_rating` to `rating_mean` for 2017–2020 in reports or dashboard.

**“Access is temporarily restricted”:** WineMag has **rate-limited or blocked your IP**.
Stop scraping, wait hours, use home Wi‑Fi (no VPN), confirm the site works in normal Chrome.
Then `python scripts/winemag_fetch_holdout_playwright.py --bootstrap --manual`. Reloading in
a loop makes the ban last longer.

**Cloudflare (403):** plain `httpx` / **headless** Playwright are usually blocked. Use a
**visible browser** once, save cookies, then fetch:

```bash
pip install playwright beautifulsoup4
playwright install chromium
# optional: export WINEMAG_PLAYWRIGHT_CHANNEL=chrome

python scripts/winemag_fetch_holdout_playwright.py --bootstrap   # complete check in browser window
python scripts/winemag_fetch_holdout_playwright.py --probe
python scripts/winemag_fetch_holdout_playwright.py --smoke-test   # one validate-pair job
python scripts/winemag_fetch_holdout_playwright.py --validate-pairs \
  --years 2017 2018 2019 2020 --max-pages 1 --max-reviews 8 --pause-between-years 45
# Example query: ?s=2018+Malbec+Mendoza+Argentina&search_type=ratings&wine_style=Red
# Progress: datasets/world/.winemag_pair_scrape_progress.json (resume on re-run)
python scripts/append_holdout_scrape_to_merged.py --input datasets/world/winemag_holdout_scraped_raw.csv --ssp ssp126
```

Session files: `datasets/world/.winemag_browser_profile/` (gitignored under `datasets/`).
Respect site terms. If the browser shows **“Whoops, our bad…”**, stop and wait 30–60 min;
resume with `--max-pages 3 --max-reviews 80 --delay 4 --pause-between-years 60` (avoid
`--max-reviews 0` with many pages).

## Standard Run

```bash
python scripts/audit_data_quality_catalog.py
python scripts/build_rag_index.py --rebuild
python -m wineclimate.cli.predict --local \
  --country US --province Oregon --variety "Pinot Noir" \
  --ssps ssp126 ssp245 ssp585
python scripts/evaluate_meteorologist_understanding.py \
  outputs/logs/artifacts/predict_US_Oregon_Pinot_Noir_result.json
```

## A1 — Literature corpus (Google Scholar)

Ingest peer-reviewed summaries into `datasets/rag_corpus/` for the **GeoSim** pathway (set `--country` / `--province` so study coordinates resolve):

```bash
pip install scholarly pyyaml
python scripts/literature_scholar_ingest.py --preset ssp_climate --max-results 12
python scripts/literature_scholar_ingest.py --preset future_forecast --max-results 15
python scripts/literature_scholar_ingest.py --preset regional --country France --province Bordeaux
python scripts/build_rag_index.py --rebuild
```

SSP126 / SSP245 / SSP585 reference text is also in `datasets/prompt_bank/ssp_scenarios_climate.md` (indexed without Scholar). Retrieval adds scenario-specific query terms per active SSP.

See [`docs/rag_corpus/README.md`](../rag_corpus/README.md).

## Full experiment re-run (local batch)

Re-run **all experiment-eligible** validate slices and overwrite existing artifacts.
Keep `REQUIRE_RETRIEVAL_EVIDENCE=1` (default) so RAG proof warnings are still logged and
stored on each run as `validation_issues` (runs are **not** aborted).

```bash
python scripts/run_experiment_rerun.py
# or step-by-step:
python scripts/audit_data_quality_catalog.py
python scripts/build_rag_index.py --rebuild
python -m wineclimate.cli.batch --local --all-validate-slices --force
python scripts/run_p0_experiment_reports.py
```

Use `--limit N` for a smoke batch. Use `--resume` (without `--force`) to skip slices that
already have all SSP runs.

Optional: after batch, re-run only rubric-failed SSPs:

```bash
python scripts/rerun_understanding_failed.py --then-p0-reports
```

## Ablation pilot (LLM vs statistical baseline)

Ablation arms on a small slice set before full-batch claims:

| Arm | Description |
|-----|-------------|
| **(a) climate_ols** | OLS `rating_mean ~ gs_mean_temp_c + gs_total_prec_mm` on historical `yearly_series`, then substitute CMIP6 growing-season GS at each target year (`wineclimate/experiment/baseline.py`). |
| **(b) no warming-harmful RAG** | Same Meteorologist prompt/LLM, but RAG passages linking warming to negative wine quality are removed before prompt injection (`wineclimate/rag/warming_harmful_filter.py`, `rag_ablation=no_warming_harmful_rag`). |
| **(c) no retrieval** | Same Meteorologist prompt/LLM, history, Jones JSON, SSP legend, and future climate, but variety / context / geosim / envsim passages are omitted and the empty-retrieval static prompt-bank prior is disabled (`rag_ablation=no_retrieval`). |

**Splits:** train &lt; 2017 | **eval** 2017–2020 (MAE/RMSE vs observed) | **test** 2030–2080 (CMIP6 forecasts, no rating truth). OLS always fits on pre-2017 years only.

Structured report: `outputs/reports/ablation/ablation.md` (+ `ablation_eval.csv`, `ablation_test_long.csv`).

```bash
# Holdout universe (49 pairs, validation.md): OLS + LLM from blind artifacts (no API)
python scripts/run_ablation_pilot.py --holdout-universe

# Full 78-pair catalog (includes pairs without holdout actual)
python scripts/run_ablation_pilot.py --all-validate-slices

# OLS only
python scripts/run_ablation_pilot.py --all-validate-slices --stats-only

# No-warming-harmful RAG arm (resumable artifacts, 49 holdout pairs; then merge — no API in pilot)
python scripts/run_ablation_no_warming_harmful_arm.py --shard-count 3 --shard-index 0

# No-retrieval arm. --workers N starts N processes on one directory.
# Resume is the default: slices that already have every SSP run are skipped.
python scripts/run_ablation_no_retrieval_arm.py --workers 3 \
  --out-dir outputs/logs/ablation_no_retrieval_20261125_144601
python scripts/run_ablation_pilot.py --holdout-universe \
  --artifacts-dir outputs/logs/blind_validation_p10p90_20260606_112622/artifacts \
  --ablation-artifacts-dir outputs/logs/ablation_no_warming_harmful_YYYYMMDD_HHMMSS/artifacts

# Optional: live API for ablation arm only (no artifact resume)
python scripts/run_ablation_pilot.py --holdout-universe --run-llm-ablation --limit 5

# Custom slices / smoke
python scripts/run_ablation_pilot.py --limit 2 --ssps ssp126 ssp585
python scripts/run_ablation_pilot.py --slice "US/Oregon/Pinot Noir"
```

Outputs: `outputs/reports/ablation/ablation.md`, `ablation_eval.csv`, `ablation_test_long.csv`.

## P0 batch reports (after full `batch --local`)

```bash
python scripts/run_p0_experiment_reports.py
```

Writes under `outputs/reports/`:

- `experiment_manifest.json` — git commit, LLM model, data file hashes, RAG index fingerprint
- `understanding_summary.json` / `.md` — full-catalog rubric scores
- `batch_benchmark_long.csv` — LLM + statistical baselines per slice × SSP × year
- `batch_benchmark_2080.csv` — wide 2080 table for papers and **statistical baselines** (`baseline_hist_mean`, `baseline_trend_linear`, `baseline_climate_ols_{ssp}`). Regenerate after batch with `python scripts/run_p0_experiment_reports.py`. The Streamlit dashboard reads **LLM 2080 ratings and understanding pass flags from live `predict_*_result.json`**, not stale `llm_ssp*` columns in this CSV.
- `understanding_by_slice.csv` / `understanding_by_run.csv` — includes public CoT metrics:
  reasoning presence, climate-number citation, proof citation coverage, chemistry warnings

## variety_recommendations_2080 (P0 field)

Each Meteorologist run must include exactly one alternative red variety for **2080**
(`variety`, `suitability_score` 0–1, non-empty `rationale`). The LLM is retried if omitted;
if still empty, a **catalog fallback** picks the next most-sampled validate variety in the
same province (tagged `catalog-fallback` in rationale).

Backfill existing batch artifacts without re-calling the LLM:

```bash
python scripts/backfill_variety_recommendations_2080.py --then-p0-reports
python scripts/backfill_variety_recommendations_2080.py --rerun-llm --replace-fallback --limit 5
```

## Rerun failed understanding runs

After P0 reports, re-run only SSP jobs that failed the rubric (keeps already-PASS runs):

```bash
python scripts/rerun_understanding_failed.py --then-p0-reports
# 14 slices with zero passing SSP: --mode not_any_ssp
# dry-run: --dry-run
```

Set `LOG_METEOROLOGIST_PROMPT=1` only when auditing the exact prompt. Normal
run logs already include per-year reasoning, proof claims, and key factors.

## Public CoT / Reasoning Trace

In this project, **CoT** means a public, auditable reasoning trace rather than
the model's hidden chain-of-thought. The artifact should expose concise
mechanistic-chain reasoning that can be checked against structured climate
inputs and cited evidence.

Each prediction year should therefore expose:

- `reasoning`: 2-4 sentences summarizing evidence -> mechanism -> impact.
- `reasoning_trace` (optional, when available): structured `evidence`,
  `mechanism`, `impact`, and `uncertainty` fields.
- `key_factors`: signed factor summaries for the year.
- `proof.claims[]`: cited retrieval, yearly, trend, or future-climate evidence.

Do not request or store full hidden chain-of-thought. The goal is traceability:
claims should be short, grounded, and easy to validate.

## Understanding Rubric

The goal is to verify **mechanistic-chain reasoning** (机制链 reasoning): climate/rating
evidence → vine physiology or ripening mechanism → rating/suitability impact. This
is **not** causal inference (no ATE, do-calculus, or counterfactual identification).
We also do not treat rubric scores as proof of unobserved chemistry.

| Score | Meaning |
| --- | --- |
| 0 | No mechanism: repeats numbers or generic suitability only. |
| 1 | Mentions climate variables but weak/no viticulture quality chain. |
| 2 | Connects observed climate variables to ripening, water/disease, or quality risk. |
| 3 | Combines climate evidence, variety specificity, uncertainty language, and grounded proof. |

Required passing condition for a run:

- `mechanism_score >= 2`
- `evidence_score >= 1`
- no warning about template reasoning, empty proof statements, or measured
  chemistry hallucination

## Reasoning Rules (mechanistic chain)

Valid **mechanistic-chain** `reasoning` should follow:

```text
available climate/rating evidence -> vine physiology or ripening mechanism -> rating/suitability impact
```

Examples of acceptable phrasing:

- "Higher future growing-season temperature may shorten Pinot Noir's ripening
  window; acidity risk is inferred from temperature and not directly measured."
- "Higher huss and precipitation increase disease/harvest-risk uncertainty as a
  domain-prior mechanism; no disease observations are available."

Examples that should fail:

- "Acidity decreased by 12%."
- "Tannin ripeness improved in 2050."
- "pH will be 3.7."
- "Projected rating for 2030 under SSP climate trajectory."

## Evidence Rules

- `proof.claims[].statement` must be non-empty.
- Evidence should cite `type: retrieval` with a valid RAG passage id, or use
  `yearly_stat`, `trend`, or `future_climate` for structured data.
- If RAG passages were provided, at least one proof claim should cite a valid
  retrieval id.

### Known issue: RAG proof citation (retained by design)

When RAG returns passages, the LLM often omits `proof.evidence` with `type: retrieval`
and a valid `ref` (e.g. `pb:context:1`). The runtime then logs:

```text
Meteorologist validation issues: [
  'proof must cite at least one retrieval id when RAG passages were provided',
  'proof does not cite a valid retrieved passage id'
]
```

**Policy for experiment re-runs:** keep this check enabled (`REQUIRE_RETRIEVAL_EVIDENCE=1`,
default). Runs still complete and artifacts are written; each `meteorologist_runs[]` entry
stores `validation_ok` and `validation_issues` for P0 reporting (`runs_missing_retrieval_proof`
in `understanding_summary.json`). Do **not** set `REQUIRE_RETRIEVAL_EVIDENCE=0` unless you
are explicitly running an ablation without RAG grounding requirements.

## Cross-SSP Check

Run the same slice for `ssp126`, `ssp245`, and `ssp585`. The rating direction
does not have to be monotonic, especially in cool-climate regions where mild
warming can be beneficial. However, the explanation must mention scenario
strength or future climate differences and justify why ratings or suitability
do or do not diverge.

## Implementation Hooks

- Prompt constraints: `models/prompts.py`
- Runtime validation: `models/validation.py`
- Rubric/scoring logic: `wineclimate/experiment/understanding.py`
- CLI evaluator: `scripts/evaluate_meteorologist_understanding.py`

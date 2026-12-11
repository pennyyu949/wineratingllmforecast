# WineClimate LLM — 项目整体框架

仓库以 **世界 WineMag 验证切片（Country × Province × Variety，N≥100，仅红酒）** 为主路径，采用 **三阶段管线**（数据质量 → RAG 检索 → 单次 LLM 预测），并通过 **实验门禁 + 机制理解评估** 控制正式实验切片，由 **微服务或本地 CLI** 编排。

---

## 1. 逻辑分层

```mermaid
flowchart TB
  subgraph data [DataLayer]
    CSV[datasets/world CSV]
    PB[datasets/prompt_bank]
    CORPUS[datasets/rag_corpus]
    IDX[outputs/rag_index]
    CSV --> Loaders
    PB --> RAGBuild
    CORPUS --> RAGBuild
    CSV --> RAGBuild
    RAGBuild --> IDX
  end

  subgraph experiment [ExperimentLayer wineclimate/experiment]
    Gate[slice_eligibility]
    Understand[understanding rubric]
    VarRec[variety_recommendations_2080]
    Base[baseline / batch_reports]
  end

  subgraph terroir [Terroir wineclimate/terroir]
    OT[OpenTopoData SRTM]
    GEO[geo lat lon alt_m]
  end

  subgraph agents [AgentLayer wineclimate/agents]
    S[Structurer Stage1]
    R[RAG Retriever Stage2]
    M[Meteorologist Stage3]
    V[Visualizer]
    ML[meteorologist_log]
    Loaders --> S
    OT --> S
    S --> GEO
    S --> Gate
    Gate --> R
    S --> R
    IDX --> R
    S --> M
    R --> M
    M --> ML
    M --> V
    M --> Understand
    M --> VarRec
  end

  subgraph dashboard [Dashboard scripts]
    ART[outputs/logs/artifacts]
    DA[dashboard_artifacts]
    DM[dashboard_maps]
    STAPP[winemag_prediction_dashboard]
    M --> ART
    ART --> DA
    DA --> STAPP
    DM --> STAPP
  end

  subgraph llm [LLMLayer models/ + utils/]
    Prompts[prompts.py]
    Client[client / meteorologist_llm]
    Val[validation.py]
    Backoff[llm_backoff.py]
    Prompts --> M
    Client --> M
    Backoff --> Client
    Val --> M
    Val --> Understand
  end

  subgraph deploy [Deployment]
    CLI[wineclimate.cli]
    GW[services/gateway]
    ST[services/structurer]
    ME[services/meteorologist]
    VI[services/visualizer]
    CLI --> agents
    GW --> ST
    GW --> ME
    GW --> VI
    ST --> S
    ME --> M
    VI --> V
  end
```

| 层级 | 目录 | 职责 |
|------|------|------|
| **配置** | [`config.py`](../config.py) | SSP、评分 0–100、LLM 模型表、RAG 参数、`legacy` 区域路径 |
| **数据** | [`wineclimate/data/world/`](../wineclimate/data/world/) | 历史/未来气候 CSV 加载、validate 目录、年聚合、趋势、[`climate_units.py`](../wineclimate/data/world/climate_units.py) 单位换算 |
| **领域** | [`wineclimate/winemag/`](../wineclimate/winemag/) | 红酒过滤、validate catalog、holdout 抓取/合并（2017–2020）、[`dashboard_artifacts`](../wineclimate/winemag/dashboard_artifacts.py) / [`dashboard_maps`](../wineclimate/winemag/dashboard_maps.py)、品种展示归一（[`utils/winemag_variety_labels`](../utils/winemag_variety_labels.py)：Shiraz≡Syrah） |
| **风土** | [`wineclimate/terroir/`](../wineclimate/terroir/) | 实验海拔：OpenTopoData SRTM + `geo` 提取（仅 `elevation_m` / `alt_m`） |
| **RAG** | [`wineclimate/rag/`](../wineclimate/rag/) | 扁平混合索引（`store`）、四路检索（`retriever`）、文献语料（`literature_corpus`）、冲突过滤与 composite 排序（`consistency` / `prompt_integration`）；详见 §5 |
| **实验** | [`wineclimate/experiment/`](../wineclimate/experiment/) | 门禁（`slice_eligibility`）、理解 rubric（`understanding`）、统计基线（`baseline`）、P0 报告（`batch_reports`）、2080 品种适宜性与备选品种（`variety_recommendations` / `suitability_thresholds`） |
| **智能体** | [`wineclimate/agents/`](../wineclimate/agents/) | Structurer / Meteorologist / Visualizer；[`meteorologist_log.py`](../wineclimate/agents/meteorologist_log.py) 记录 reasoning / proof |
| **LLM** | [`models/`](../models/) + [`utils/llm_backoff.py`](../utils/llm_backoff.py) | OpenAI 兼容客户端、Prompt、JSON 解析、校验（含机制链）、连接重试 |
| **服务** | [`services/`](../services/) | FastAPI 薄封装（端口 8000–8003） |
| **入口** | [`wineclimate/cli/`](../wineclimate/cli/) | 本地单切片 [`predict`](../wineclimate/cli/predict.py)、批量 [`batch`](../wineclimate/cli/batch.py) |
| **遗留** | [`legacy/`](../legacy/) | 旧 `experiments/` 区域 config + 0–5 分实验 |
| **产出** | `outputs/` | `logs/`、`logs/artifacts/`、`jobs/`、`rag_index/`、图表 |

---

## 2. GROVE 映射（葡萄酒版）

| 阶段 | GROVE（森林碳汇） | 本项目实现 |
|------|-------------------|------------|
| **Stage 1** | 图像增强 + 质量分层 | **Structurer**：`yearly_series`（评分、gs 温/降水/rsds/huss、按酒年对齐的 `national_vineyard_area_ha`）、5 维 `trends`、`region.lat/lon`（省份质心）、`terroir.elevation_m`（OpenTopoData SRTM 30m，失败则省份查表）、`meta.data_quality` |
| **Stage 2** | 多路 RAG | 多路检索 → 一致性过滤 → **composite 排序（相似度+来源可靠性+pathway prior）→ top-5 结构化注入 prompt** |
| **Stage 3** | 5 步递进 LLM | **单次 Meteorologist**（2017–2080 `predicted_rating` + 逐年 `growth_suitability` + `proof` + 机制链 `reasoning`）；多 SSP / 多 run → **Visualizer** 区间 p10–p90 |
| **2080 品种建议** | — | **`variety_recommendations_2080`**：备选品种与适宜度；[`variety_recommendations.py`](../wineclimate/experiment/variety_recommendations.py) 做省级共识对齐、poor-slice  catalog 回退、适宜/边际/差分级（[`suitability_thresholds.py`](../wineclimate/experiment/suitability_thresholds.py)） |
| **实验门禁** | — | **slice_eligibility**：`experiment_recommended`、气候异常；predict/batch/gateway 默认拒绝低质量切片 |
| **理解评估** | — | **understanding** + `validate_mechanistic_reasoning()`：**机制链 reasoning**（气候证据 → 生理/成熟机制 → 评分影响）；不声称未观测的酸度/pH/Brix 等实测值 |

---

## 3. 端到端数据流（单切片预测）

```mermaid
sequenceDiagram
  participant User
  participant CLI as cli/predict
  participant Gate as experiment/slice_eligibility
  participant ST as structurer_core
  participant RAG as rag/retriever
  participant MET as meteorologist_core
  participant LLM as models/meteorologist_llm
  participant VIZ as visualizer_core
  participant Eval as scripts/evaluate_meteorologist_understanding

  User->>CLI: country, province, variety, ssps[]
  CLI->>ST: run_structurer()
  ST->>ST: aggregate_yearly, build_trends, assess_data_quality
  ST->>ST: province_centroid + get_elevation_m (OpenTopoData alt_m)
  ST-->>CLI: StructurerOutput JSON + geo {lat, lon, alt_m}

  CLI->>Gate: require_experiment_eligible() unless --allow-low-quality
  Gate-->>CLI: pass or exit 2

  loop each SSP in ssps
    CLI->>MET: run_meteorologist(structurer, ssp)
    MET->>RAG: retrieve_for_forecast()
    RAG-->>MET: RetrievalBundle
    MET->>MET: build_meteorologist_prompt + future climate + Jones
    MET->>LLM: call_meteorologist_llm() via llm_backoff
    LLM-->>MET: predictions + proof + reasoning
    MET->>MET: normalize + validate (incl. mechanistic)
    MET->>MET: variety_recommendations post-process (consensus / poor / retain)
    MET-->>CLI: one MeteorologistOutput run
  end

  CLI->>VIZ: build_rating_intervals(meteorologist_runs)
  VIZ-->>CLI: intervals
  CLI-->>User: artifact JSON + log

  opt post-run QA
    User->>Eval: assess artifact mechanism/evidence scores
  end
```

**关键产物字段**（`outputs/logs/artifacts/predict_*_result.json`）

| 字段 | 说明 |
|------|------|
| `geo` | 实验用 WGS-84 位置：`lat`, `lon`, `alt_m`（与 Structurer 一致；`alt_m` 来自 OpenTopoData 或省份回退） |
| `structurer` | 完整 Stage 1 输出 |
| `structurer.region` | `country`, `province`, `lat`, `lon`（[`province_centroid`](../utils/winemag_geo_centroids.py)） |
| `structurer.terroir` | `elevation_m`（米，与 `geo.alt_m` 一致） |
| `structurer.yearly_series[]` | 逐年评分与生长季气候；`national_vineyard_area_ha` 为国家 FAO 面积按酒年对齐，非产区面积 |
| `structurer.trends` | `rating`, `gs_temp`, `gs_prec`, `gs_rsds`, `gs_huss` → `steady\|grow\|down` |
| `structurer.meta` | `data_quality`, `data_quality_score`, `experiment_recommended`, `quality_notes` |
| `meteorologist_runs[]` | 每个 SSP（× `n_runs`）一条完整 Meteorologist 输出 |
| `meteorologist_runs[].predictions[]` | `predicted_rating`, `growth_suitability`, `confidence`, `reasoning`（气候→机制→评分链） |
| `meteorologist_runs[].variety_recommendations_2080[]` | 2080 最高适宜度备选品种（单条）、`suitability_score`、`rationale`；经省级共识 / catalog 回退后处理 |
| `meteorologist_runs[].proof.claims[]` | 非空 `statement`；`evidence[]` 含 `retrieval` / `yearly_stat` / `trend` / `future_climate` |
| `meteorologist_runs[].retrieval` | 本次 RAG 段落与 pathway 统计 |
| `retrieval_by_ssp` | 按 SSP 索引的 retrieval 摘要 |
| `intervals[]` | 各 SSP × 目标年的 rating/suitability 分位（p10–p90；**不含** reasoning） |
| `experiment_gate` | 写入 artifact 的门禁元数据副本 |

全目录审计：`python scripts/audit_data_quality_catalog.py` → `outputs/data_quality_audit.json`。

**Holdout 与看板**：历史 CSV 使用 `*_with_holdout.csv`（2017–2020 新抓取评分并入）。Streamlit 看板（[`winemag_prediction_dashboard.py`](../scripts/winemag_prediction_dashboard.py)）从 **`outputs/logs/artifacts/` 实时 JSON** 读 LLM 预测；`outputs/reports/batch_benchmark_*.csv` 仅作基线列合并。部分切片在 **Region & variety detail** 展示 2017–2020 实际均值 vs LLM 对照（见 [`holdout_validation.py`](../wineclimate/winemag/holdout_validation.py)）；Structurer 的 `yearly_series` 仍含 holdout 年评分，故该对照**不是**盲测 out-of-sample，协议见 [`PROTOCOL.md`](experiments/PROTOCOL.md#holdout-ratings-20172020)。

---

## 4. 目录树（核心）

```
wineandclimatellm/
├── config.py                      # SSP、评分 0–100、LLM/RAG、门禁开关
├── pyproject.toml                 # 包元数据；optional-deps 与 requirements-base 对齐
├── requirements-base.txt          # 核心 pin（batch / gateway / RAG TF-IDF）
├── requirements-viz-dashboard.txt # matplotlib, cartopy, streamlit, plotly
├── requirements.txt               # 本地 pip 全量（-r base + viz）
├── requirements-docker.txt        # Docker API 镜像（仅 base）
├── requirements-neural.txt        # 可选 sentence-transformers（PyTorch）
├── requirements-dev.txt           # pytest, playwright, scholarly
├── environment.yml                # conda env `solar`（Python 3.10）
├── Dockerfile                     # pip install -r requirements-docker.txt -e ".[services,llm]"
├── docker-compose.yml             # gateway 8000, structurer 8001, meteorologist 8002, visualizer 8003
├── wineclimate/                   # ★ 新世界管线主包
│   ├── agents/
│   │   ├── structurer_core.py
│   │   ├── meteorologist_core.py   # RAG + LLM + variety_recommendations 后处理
│   │   ├── meteorologist_log.py
│   │   ├── visualizer_core.py
│   │   └── schemas/                # StructurerOutput, MeteorologistOutput（含 variety_recommendations_2080）
│   ├── cli/
│   │   ├── predict.py              # --local | gateway；写出 artifact + log
│   │   ├── batch.py                # validate catalog × gateway jobs
│   │   └── slice_local.py          # artifact.geo、本地写盘
│   ├── data/world/                 # loaders, catalog, aggregate_yearly, forecast_climate, climate_units
│   ├── experiment/
│   │   ├── slice_eligibility.py
│   │   ├── understanding.py
│   │   ├── baseline.py             # 历史均值 / OLS 基线 → benchmark CSV
│   │   ├── batch_reports.py        # manifest、understanding、benchmark 表
│   │   ├── variety_recommendations.py
│   │   ├── suitability_thresholds.py
│   │   ├── manifest.py / rerun_failed.py
│   ├── rag/                        # §5
│   ├── prompt_bank/
│   ├── winemag/
│   │   ├── filters.py, catalog.py, prepare.py
│   │   ├── holdout.py, holdout_validation.py, holdout_repair.py
│   │   ├── *_holdout.py            # 按国别抓取/合并辅助（AU, FR, US, IT, …）
│   │   ├── dashboard_artifacts.py  # index_artifacts, batch_summary_table
│   │   ├── dashboard_maps.py       # Plotly 世界地图、2080 适宜性前后对比
│   │   ├── rating_aggregate.py, rating_quality.py
│   │   └── validate_pair_search.py, winemag_scrape.py, cloudflare_browser.py
│   ├── terroir/                    # elevation, opentopo, geo
│   ├── env.py, logging_setup.py, paths.py, ssp_labels.py
├── models/
│   ├── client.py, prompts.py, meteorologist_llm.py, validation.py
│   ├── json_parser.py, prediction_handler.py
│   ├── conversation.py, prediction.py   # legacy 区域
├── utils/
│   ├── llm_backoff.py, llm_predictions_io.py
│   ├── winemag_variety_labels.py   # variety_group_key / display（Shiraz≡Syrah）
│   ├── winemag_map.py, winemag_geo_centroids.py, winemag_regional_mapping.py, …
├── services/                       # FastAPI 薄封装 → wineclimate.agents
│   ├── gateway/app.py
│   ├── structurer|meteorologist|visualizer/app.py
│   └── common.py
├── scripts/
│   ├── build_rag_index.py, smoke_rag_retrieval.py
│   ├── run_p0_experiment_reports.py, audit_data_quality_catalog.py
│   ├── winemag_prediction_dashboard.py
│   ├── evaluate_meteorologist_understanding.py
│   ├── backfill_variety_recommendations_2080.py, align_province_variety_recommendations.py
│   ├── winemag_*holdout*, append_holdout_scrape_to_merged.py
│   ├── plot_nature_rating_change_figure.py
│   └── archive/                    # 旧区域 ETL / 论文表
├── legacy/                         # 旧区域 experiments + visualization
├── datasets/                       # （gitignore）world CSV、prompt_bank、rag_corpus
├── docs/                           # ARCHITECTURE, PROTOCOL, BACKLOG, methodology, tables
└── outputs/
    ├── logs/predict_*.log
    ├── logs/artifacts/predict_*_result.json
    ├── reports/                    # batch_benchmark_*.csv（基线；看板 LLM 列以 artifact 为准）
    ├── rag_index/
    ├── figures/                    # 论文图（如 nature_rating_change_worldmap）
    └── data_quality_audit.json
```

---

## 4.1 预测看板与 Holdout 管线

### Streamlit 看板

[`scripts/winemag_prediction_dashboard.py`](../scripts/winemag_prediction_dashboard.py) 三页：**Global overview**（世界地图 + 2080 适宜性前后）、**Region & variety detail**（单切片历史/预测、2080 适宜性、holdout 对照表）、**By country**（2020–2080 预测表与品种散点图）。

| 模块 | 职责 |
|------|------|
| [`dashboard_artifacts.py`](../wineclimate/winemag/dashboard_artifacts.py) | `index_artifacts()`、`batch_summary_table()`、`predictions_table()`；白品种与 catalog 外切片过滤 |
| [`dashboard_maps.py`](../wineclimate/winemag/dashboard_maps.py) | `catalog_geo_frame`、`build_global_catalog_map`、适宜性地图；品种配色经 `variety_group_key`（Syrah→Shiraz 展示） |
| [`utils/winemag_variety_labels.py`](../utils/winemag_variety_labels.py) | `variety_group_key` / `variety_display_label`；聚合与 UI 统一为 **Shiraz**，artifact 内 `variety` 键不变 |

**数据优先级**：LLM 评分与 understanding 标志来自磁盘 `predict_*_result.json`；`batch_benchmark_2080.csv` 等报告 CSV 仅合并统计基线列。

### Holdout（2017–2020）

| 步骤 | 脚本 / 模块 |
|------|-------------|
| 目标切片与 URL | `winemag_scrape_holdout.py`, `validate_pair_search.py` |
| Playwright 抓取 | `winemag_fetch_holdout_playwright.py` |
| 并入气候 CSV | `append_holdout_scrape_to_merged.py`, `winemag_ingest_holdout.py` |
| 按国 consolidate | `consolidate_*_holdout.py`（AU, FR, US, IT, …） |
| 看板对照表 | `holdout_validation.holdout_llm_comparison_table` |

合并后文件名模式：`winemag_dashboard_filtered_rows_with_climate_{ssp}_with_holdout.csv`。

---

## 5. RAG 索引与检索（Stage 2）

**多路检索**：同一扁平索引内按 `pathway` 分流，查询时用文本 hybrid、Haversine（GeoSim）、环境向量余弦（EnvSim）三种相似度介质；在线阶段再经 **冲突过滤 → composite 排序 → 字符预算** 注入 Meteorologist prompt。文献 ingest 与索引说明见 [`docs/rag_corpus/README.md`](rag_corpus/README.md)。

### 5.1 索引设计（`wineclimate/rag/store.py`）

**形态**：单进程内 `RagIndex`，持久化为 `outputs/rag_index/index.pkl`（`meta.txt` 仅记录 `n_docs`）。非分库 Elasticsearch；所有 chunk 共用一个 `documents[]`，检索时按字段与 `pathway` 选择打分函数。

```mermaid
flowchart LR
  subgraph build [build_index]
    PB[prompt_bank + Jones]
    LIT[rag_corpus manifest]
    SL[validate 全切片]
    PB --> IDX[RagIndex]
    LIT --> IDX
    SL --> IDX
    IDX --> PKL[index.pkl]
  end
```

| 语料源 | 构建入口 | ID 前缀 | 默认 pathway |
|--------|----------|---------|--------------|
| [`datasets/prompt_bank/`](../datasets/prompt_bank/) + Jones JSON | [`chunking.py`](../wineclimate/rag/chunking.py) | `pb:` | `variety` / `context` |
| [`datasets/rag_corpus/`](../datasets/rag_corpus/)（`manifest.yaml` + `.md`） | [`literature_corpus.py`](../wineclimate/rag/literature_corpus.py) | `lit:` | `geosim` |
| validate catalog 逐切片摘要 | [`slice_index.py`](../wineclimate/rag/slice_index.py) | `sl:` | `envsim` |

**单条文档字段**（`add_documents` 规范化后）：

| 字段 | 说明 |
|------|------|
| `id`, `text`, `pathway`, `source`, `tags` | 全文检索与溯源（`source` 如 `jones_…json`、`literature:…`、`slice:Country:Province:Variety`） |
| `slice_key` | `(country, province, variety)`，仅校准切片 |
| `feature_vector` | 11 维 EnvSim 向量（见下） |
| `lat`, `lon` | 文献研究站点 WGS84（manifest 或省份质心） |
| `evidence_n` | WineMag `n_samples` 或 Scholar 引用数（冲突消解优先级） |

**`build()` 衍生的内存结构**：

- `_bm25`：`rank_bm25.BM25Okapi`（按 token 语料）
- `_dense`：与 query 同空间的嵌入矩阵（`RAG_EMBED_KIND`：`tfidf` 默认 \| `hash` \| `sentence_transformers`）
- `_geo_latlon` + `_geo_indices`：`pathway=geosim` 且有坐标的文档
- `_envsim_features` + `_envsim_indices`：带 `feature_vector` 的 `envsim` / 部分 `geosim` 文献

**文本路得分**（`search()`）：`hybrid = RAG_HYBRID_ALPHA × norm(BM25) + (1−α) × norm(dense)`，再乘来源权重（Jones、SSP、`literature:`、`slice:`）及文献加成（`future_forecast`、`candidate_journal` 等，见 `literature_filters` / `literature_journals`）。

**EnvSim 11 维**（[`slice_index.slice_feature_vector`](../wineclimate/rag/slice_index.py)）：`lat, lon, elev_km, 5×近年生长季气候均值, 3×趋势编码(rating/gs_temp/gs_prec)`；查询时对 `_envsim_features` 做余弦相似（[`envsim.py`](../wineclimate/rag/envsim.py)）。**在线预测**时 `elev_km` 来自 Structurer `terroir.elevation_m`（OpenTopoData）；**离线索引构建**（`build_slice_documents`）仍用省份近似海拔表，避免对全 catalog 批量打外部 API。

**GeoSim**：`exp(−km / RAG_GEOSIM_SCALE_KM)`（[`geosim.py`](../wineclimate/rag/geosim.py)），可与 25% 文本 hybrid 混合。

构建命令：`python scripts/build_rag_index.py [--rebuild]` → `rag.store.build_index()`。

### 5.2 在线检索（`wineclimate/rag/retriever.py`）

入口：`retrieve_for_forecast(structurer, ssp=…)`，由 [`meteorologist_core.py`](../wineclimate/agents/meteorologist_core.py) 在每个 SSP 上调用。

```mermaid
flowchart TD
  ST[Structurer JSON]
  ST --> Q1[variety query]
  ST --> Q2[context + ssp_rag_query]
  ST --> Q3[geosim 坐标 + 文献 query]
  ST --> Q4[envsim 11维向量]
  IDX[(RagIndex)]
  Q1 --> IDX
  Q2 --> IDX
  Q3 --> IDX
  Q4 --> IDX
  IDX --> CAND[candidates 合并]
  CAND --> CF[resolve_source_conflicts]
  CF --> RK[rank_and_select_for_prompt top-N]
  RK --> TRIM[RAG_MAX_CHARS]
  TRIM --> BUNDLE[RetrievalBundle]
  BUNDLE --> PROMPT[build_meteorologist_prompt]
```

| 路径 | 检索 API | 查询构造要点 |
|------|----------|--------------|
| **variety** | `search(..., pathway=variety)` | 品种名、Jones 成熟窗口、趋势、SSP |
| **context** | `search(..., pathway=context)` ×2 | 本地近年 gs 气候 + 风土（query 含 `lat`/`lon`/`elevation_m`）；另 [`ssp_rag_query`](../wineclimate/rag/ssp_climate.py) 专查 SSP 语境 |
| **geosim** | `search_geosim(lat, lon, query)` | 需坐标（Structurer `region` 或 [`province_centroid`](../utils/winemag_geo_centroids.py)） |
| **envsim** | `search_envsim(qvec, exclude_slice_key=…)` | 查询向量含 `lat/lon/elev_km`（来自 Structurer terroir）；**排除当前切片**，避免自引用 |

**索引缺失**：`FileNotFoundError` → 空 `RetrievalBundle`（`query_summary=index_missing`），Meteorologist 仍可运行但无检索块。

**Composite 排序**（[`prompt_integration.py`](../wineclimate/rag/prompt_integration.py)，默认 `RAG_PROMPT_TOP_N=5`）：

\[
0.45 \times \text{similarity} + 0.35 \times \text{source\_reliability} + 0.20 \times \text{pathway\_prior}
\]

来源层级示例：同行评审期刊 > Jones / validate 切片经验 > prompt bank > 灰色文献。格式化输出见 `format_structured_retrieval_bundle()`（含 `passage_id`、Relevance、`proof.evidence` 须 `type=retrieval` + `ref=`）。

**冲突过滤**（[`consistency.py`](../wineclimate/rag/consistency.py)）：温度/降水/评分/适宜性等主题立场相反时，保留更大 `evidence_n`（或 attention 权重）的一方，抑制条目写入 `consistency_notes`。

**未接入主路径**：[`fusion.py`](../wineclimate/rag/fusion.py) 的 `attention_fuse_passages()` 已实现并有单测，但 **`retrieve_for_forecast` 当前不使用**；主路径为冲突过滤 + composite 排序。

### 5.3 模块一览

| 模块 | 职责 |
|------|------|
| [`store.py`](../wineclimate/rag/store.py) | `RagIndex`、hybrid 检索、持久化、`build_index` |
| [`retriever.py`](../wineclimate/rag/retriever.py) | 四路 query、`retrieve_for_forecast` |
| [`chunking.py`](../wineclimate/rag/chunking.py) | prompt_bank / Jones 切块（~900 字符） |
| [`slice_index.py`](../wineclimate/rag/slice_index.py) | validate 切片校准文档与特征向量 |
| [`literature_corpus.py`](../wineclimate/rag/literature_corpus.py) | manifest → markdown 切块、坐标与 province 气候向量 |
| [`literature_filters.py`](../wineclimate/rag/literature_filters.py) | 未来预测 horizon、ingest 过滤 |
| [`literature_journals.py`](../wineclimate/rag/literature_journals.py) | 候选期刊列表与检索加成 |
| [`scholar_fetch.py`](../wineclimate/rag/scholar_fetch.py) | Scholar ingest 底层 |
| [`abstract_enrichment.py`](../wineclimate/rag/abstract_enrichment.py) | 摘要补全与清洗 |
| [`prompt_integration.py`](../wineclimate/rag/prompt_integration.py) | composite 分、结构化 prompt 段落 |
| [`source_attribution.py`](../wineclimate/rag/source_attribution.py) | 引用行与 tier 标签 |
| [`consistency.py`](../wineclimate/rag/consistency.py) | 多源冲突消解 |
| [`ssp_climate.py`](../wineclimate/rag/ssp_climate.py) | SSP 标签与 RAG query 后缀 |
| [`schemas.py`](../wineclimate/rag/schemas.py) | `KnowledgePassage`、`RetrievalBundle` |
| [`fusion.py`](../wineclimate/rag/fusion.py) | 可选 attention 融合（实验性） |
| [`data_quality.py`](../wineclimate/rag/data_quality.py) | Structurer 侧数据质量（Stage 1，非索引） |

### 5.4 确认索引与匹配是否可用

| 层级 | 检查 | 命令 / 期望 |
|------|------|-------------|
| **A. 索引存在** | `index.pkl` + `meta.txt` 中 `n_docs > 0` | `python scripts/build_rag_index.py --rebuild` |
| **B. 端到端召回** | 非空 `passages`；pathway 含 variety/envsim/geosim 之一；EnvSim **无自切片** | `python scripts/smoke_rag_retrieval.py` |
| **C. 单切片调试** | artifact 中 `meteorologist_runs[].retrieval.pathway_counts` | `python -m wineclimate.cli.predict --local …` |
| **D. 单元测试** | 度量与冲突逻辑 | `pytest tests/test_geosim_envsim.py tests/test_rag_consistency.py tests/test_rag_fusion.py tests/test_source_attribution.py tests/test_literature_corpus.py -q` |
| **E. proof 引用** | `REQUIRE_RETRIEVAL_EVIDENCE=1` 时 evidence 引用本次 `retrieval_ids` | 见 §7 配置表 |

文献更新后须 **重建索引**（manifest / `.md` 变更不会自动进入 `index.pkl`）。

---

## 6. 模块依赖关系（简图）

```
wineclimate.cli.predict (--local)
    → structurer_core → data.world.* + rag.data_quality + winemag.* + terroir.get_elevation_m (OpenTopoData)
    → slice_local: artifact.geo {lat, lon, alt_m}
    → slice_eligibility.require_experiment_eligible (unless --allow-low-quality)
    → loop ssps:
        meteorologist_core → rag.retriever + models.prompts + models.meteorologist_llm
                            → models.validation (predictions, proof, mechanistic, variety_recommendations_2080)
                            → experiment.variety_recommendations (province consensus, poor reconcile, retain-suitable)
                            → meteorologist_log
    → visualizer_core.build_rating_intervals
    → write artifact JSON → outputs/logs/artifacts/

scripts/run_p0_experiment_reports.py
    → experiment.batch_reports + baseline.py → outputs/reports/*.csv

scripts/winemag_prediction_dashboard.py
    → dashboard_artifacts + dashboard_maps (live artifacts; optional gateway live predict)

wineclimate.cli.batch
    → filter_catalog_for_experiment (default)
    → HTTP POST gateway /jobs/predict per slice

services.gateway
    → structurer → gate → meteorologist (per ssp) → visualizer
    → outputs/jobs/{job_id}/*.json

models.validation.validate_meteorologist_result
    → validate_predictions + proof + retrieval refs
    → validate_mechanistic_reasoning → wineclimate.experiment.understanding

scripts/evaluate_meteorologist_understanding.py
    → understanding.assess_meteorologist_understanding (artifact or single run)

scripts/build_rag_index.py
    → rag.store.build_index
        ← rag.chunking (prompt_bank)
        ← rag.literature_corpus.chunk_literature_entries (rag_corpus + hist climate)
        ← rag.slice_index.build_slice_documents (validate catalog)

scripts/literature_scholar_ingest.py → rag_corpus manifest + .md → build_rag_index --rebuild
```

**原则**：`wineclimate/agents` 不直接调 HTTP；`services/*` 只做校验与 `run_*` 转发；重逻辑在 `wineclimate` 与 `models`；所有 OpenAI `chat.completions` 调用应经 `utils.llm_backoff` 以应对代理瞬时断连。

---

## 7. 配置、依赖与环境

### 7.1 Python 环境与依赖（已收敛）

三套安装共用 **`requirements-base.txt`** 中的版本 pin（**Python 3.11**）。详见 [`BACKLOG.md` §9](experiments/BACKLOG.md#9-依赖与环境收敛已完成)。

| 场景 | 命令 / 文件 |
|------|-------------|
| Pip 全量（含看板/地图） | `pip install -r requirements.txt` |
| Conda | `conda env create -f environment.yml` → `conda activate solar` |
| Docker API 服务 | `docker compose build`（`requirements-docker.txt` + `pip install -e ".[services,llm]"`） |
| 神经 RAG 嵌入（可选） | `pip install -r requirements-neural.txt`（拉 PyTorch；默认 `RAG_EMBED_KIND=tfidf` 不需要） |
| 开发 / 抓取 | `pip install -r requirements-dev.txt` |

`pyproject.toml` 的 `[project]` 与 `optional-dependencies` 与上述 pin 一致；CLI 入口：`wineclimate-predict`、`wineclimate-batch`。

### 7.2 环境变量与运行时配置

| 变量 / 配置项 | 作用 |
|---------------|------|
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | LLM 网关（兼容 OpenAI 的代理） |
| `LLM_MODEL` | 默认模型键（见 `config.LLM_MODELS`） |
| `METEOROLOGIST_FALLBACK_MODELS` | 主模型无 predictions 时的回退链 |
| `RAG_EMBED_KIND` | `tfidf`（默认）\| `hash` \| `sentence_transformers` |
| `RAG_EMBED_MODEL` | ST 模型名（默认 `all-MiniLM-L6-v2`） |
| `RAG_INDEX_DIR` | 默认 `outputs/rag_index` |
| `RAG_TOP_K` | 每路检索候选条数（默认 3） |
| `RAG_PROMPT_TOP_N` | composite 排序后进入 prompt 的条数（默认 5） |
| `RAG_MAX_CHARS` | 检索块总字符上限（默认 2500） |
| `RAG_HYBRID_ALPHA` | BM25 在 hybrid 中的权重（默认 0.6） |
| `RAG_GEOSIM_SCALE_KM` | GeoSim 距离衰减尺度（默认 1500 km） |
| `RAG_SCORE_W_SIMILARITY` / `_RELIABILITY` / `_PRIOR` | composite 三项权重（默认 0.45 / 0.35 / 0.20） |
| `RAG_FUSION_*` | attention 融合超参（仅 `fusion.py` 实验路径；主检索未使用） |
| `EXPERIMENT_REQUIRE_RECOMMENDED` | `1` 时低质量切片在 predict/batch/gateway 中被拒绝 |
| `REQUIRE_RETRIEVAL_EVIDENCE` | `1` 时 `proof` 须引用本次 `retrieval_ids` |
| `LOG_METEOROLOGIST_PROMPT` | `1` 时在 log 中写入完整 Meteorologist prompt（调试用） |
| `LOG_LEVEL` | 默认 INFO |

**海拔（Terroir）**：Structurer 通过 [`get_elevation_m`](../wineclimate/terroir/elevation.py) 在有 `region.lat/lon` 时调用 [OpenTopoData](https://www.opentopodata.org/) `srtm30m`（[`opentopo.py`](../wineclimate/terroir/opentopo.py)）；无坐标或 API 失败时回退 [`province_elevation_m`](../utils/winemag_geo_centroids.py)。实验产物顶层 [`geo`](../wineclimate/terroir/geo.py) 与 Meteorologist 紧凑 JSON 字段 `lat` / `lon` / `alt_m` 一致。批量报告（[`batch_reports.py`](../wineclimate/experiment/batch_reports.py)）的 benchmark CSV 含这三列。离线索引构建不调用 OpenTopoData。

**实验门禁**：[`wineclimate/experiment/slice_eligibility.py`](../wineclimate/experiment/slice_eligibility.py) 在 Structurer 之后、Meteorologist 之前检查 `experiment_recommended` 与气候异常；`cli/batch` 默认 `filter_catalog_for_experiment`；gateway `only_experiment_recommended` 同理。审计：`python scripts/audit_data_quality_catalog.py`。

**理解评估**：[`wineclimate/experiment/understanding.py`](../wineclimate/experiment/understanding.py) 对单次 run 或 artifact 打 `mechanism_score` / `evidence_score` / `ssp_consistency_score`；正式实验门槛见 [`docs/experiments/PROTOCOL.md`](experiments/PROTOCOL.md)。

评分标尺：**0–100**（`RATING_SCALE_MIN/MAX`），目标年：`FUTURE_TARGET_YEARS` = 2017…2080；生长季气候 **2017–2080** 来自 `region_climate_future_{ssp}.csv`。默认 SSP：`ssp126`, `ssp245`, `ssp585`。

---

## 8. 运行方式对照

| 场景 | 命令 / 入口 |
|------|-------------|
| 本地单切片（无 Docker） | `python -m wineclimate.cli.predict --local --country US --province Oregon --variety "Pinot Noir" --ssps ssp126 ssp245 ssp585` |
| 跳过低质量门禁（仅调试） | 同上 + `--allow-low-quality` |
| 批量 validate 切片 | `docker compose up` → `python -m wineclimate.cli.batch --all-validate-slices [--limit N]` |
| 微服务单作业 | `POST http://127.0.0.1:8000/jobs/predict`（body 含 `ssps`, `only_experiment_recommended`） |
| 仅 Structurer | `run_structurer(...)` 或 `POST :8001/structure` |
| 构建 RAG 索引 | `python scripts/build_rag_index.py --rebuild` |
| 文献 ingest（后须 rebuild） | `python scripts/literature_scholar_ingest.py --preset future_forecast`（见 [`docs/rag_corpus/README.md`](rag_corpus/README.md)） |
| 检索 smoke | `python scripts/smoke_rag_retrieval.py` |
| 机制理解评估 | `python scripts/evaluate_meteorologist_understanding.py outputs/logs/artifacts/predict_*_result.json` |
| 数据质量审计 | `python scripts/audit_data_quality_catalog.py` |
| Streamlit 看板 | `streamlit run scripts/winemag_prediction_dashboard.py`（`ARTIFACTS_DIR` 默认 `outputs/logs/artifacts`；改代码后需重启以清 `@st.cache_data`） |
| P0 报告 CSV | `python scripts/run_p0_experiment_reports.py` → `outputs/reports/` |
| 2080 品种建议回填 | `python scripts/backfill_variety_recommendations_2080.py` |
| Holdout 抓取与合并 | 见 [`PROTOCOL.md` Holdout 表](experiments/PROTOCOL.md#holdout-ratings-20172020) |
| 论文世界地图图 | `python scripts/plot_nature_rating_change_figure.py` → `outputs/figures/` |
| 旧区域实验 | `python -m legacy.predict_ratings_llm --region Bordeaux` |

日志与 artifact：`outputs/logs/predict_*_<ts>.log`，`outputs/logs/artifacts/predict_*_result.json`。

标准实验前检查清单见 [`docs/experiments/PROTOCOL.md`](experiments/PROTOCOL.md)。

---

## 9. 与 Legacy 的边界

| 维度 | World 管线（新） | Legacy |
|------|------------------|--------|
| 地理单元 | Country + Province + Variety | 波尔多等 `PREPROCESSED_DIRS` 区域 |
| 酒种 | 仅红酒（`winemag/filters`） | 区域配置决定 |
| 评分 | 0–100 | 通常 0–5 |
| Structurer / RAG / 门禁 | 有 | 无 |
| 机制理解评估 | `understanding` + eval 脚本 | 无 |
| 入口 | `wineclimate.cli` / `services/*` | `legacy/experiments/`, `legacy/predict_ratings_llm` |
| 可视化 | `scripts/winemag_prediction_dashboard.py`、`plot_nature_rating_change_figure.py` | `legacy/visualization/*` |
| Holdout / 抓取 | `wineclimate/winemag/*_holdout.py` + `scripts/winemag_*holdout*` | 无 |

两套代码 **共用** `models/` 中客户端与 `utils/llm_backoff`，但 **不应** 将 legacy 区域路径硬编码进 `wineclimate.data.world`。

---

## 10. 扩展点

### 10.1 已实现能力

- **实验地理位置（lat / lon / alt_m）**：Structurer 写入 `region` + `terroir`；[`slice_local.py`](../wineclimate/cli/slice_local.py) 写出 artifact `geo`；[`compact_structurer_for_prompt`](../models/prompts.py) 向 Meteorologist 注入 `lat`/`lon`/`alt_m`；RAG EnvSim 查询向量使用 Structurer 海拔（§5.1–5.2）。
- **OpenTopoData 海拔**：[`opentopo.py`](../wineclimate/terroir/opentopo.py) 批量/单点 SRTM 30m；[`get_elevation_m`](../wineclimate/terroir/elevation.py) 在线调用，失败回退省份表。

### 10.2 RAG 相关（已实现）

- **扁平混合索引**：`pb:` / `lit:` / `sl:` 三类语料 → `outputs/rag_index/index.pkl`（§5.1）。
- **四路检索**：`variety`、`context`、`geosim`、`envsim`；EnvSim 查询排除当前 `slice_key`。
- **外部文献语料**：`datasets/rag_corpus/` + `manifest.yaml`；ingest：`scripts/literature_scholar_ingest.py`；摘要修复：`scripts/literature_refresh_abstracts.py`；切块 pathway 为 `geosim`（非独立 `literature` 通路名）。
- **在线后处理**：`resolve_source_conflicts` + composite 排序 + `source_attribution` 结构化注入 prompt。
- **校验与 smoke**：`REQUIRE_RETRIEVAL_EVIDENCE`、`scripts/smoke_rag_retrieval.py`、`tests/test_rag_*.py` 等。

### 10.3 待办（后续 PR / BACKLOG）

| 项 | 说明 |
|----|------|
| **Holdout 真盲评** | 若需 out-of-sample：在 Structurer/Meteorologist prompt 中遮蔽 2017–2020 `rating_mean`（当前看板对照非盲测） |
| **Stage 3b** | `rag/retriever.py` 增加 `filter_for_stage()`，接多步 Meteorologist |
| **Attention 融合接入主路径** | `fusion.attention_fuse_passages()` 未用于 `retrieve_for_forecast` |
| **离线索引海拔** | `build_rag_index` 仍用省份表；可选 OpenTopo 批量刷新 `sl:` 的 `elev_km` |
| **Benchmark / 基线加强** | formal MAE/RMSE、按 country 分层（BACKLOG §2） |
| **RAG 语料 / 索引** | 增量 rebuild、更多文献（BACKLOG §5） |
| **检索与结果质量指标** | evidence 覆盖率、跨 SSP 检查（BACKLOG §7） |
| **CI** | GitHub Actions：pytest + 可选 audit（BACKLOG §10） |

工程待办清单：[`docs/experiments/BACKLOG.md`](experiments/BACKLOG.md)（§9 依赖收敛已完成）。

---

## 11. 相关文档

- 实验协议（门禁 + rubric）：[`docs/experiments/PROTOCOL.md`](experiments/PROTOCOL.md)
- 待办与后续实验：[`docs/experiments/BACKLOG.md`](experiments/BACKLOG.md)
- RAG 文献语料 ingest：[`docs/rag_corpus/README.md`](rag_corpus/README.md)
- 方法细节：[`docs/methodology/METHODOLOGY.md`](methodology/METHODOLOGY.md)
- 快速上手：[`README.md`](../README.md)
- Legacy：[`legacy/README.md`](../legacy/README.md)

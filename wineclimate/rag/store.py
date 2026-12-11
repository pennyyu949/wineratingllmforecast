"""Hybrid BM25 + dense RAG index (pickle persistence)."""
from __future__ import annotations

import logging
import pickle
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from config import RAG_EMBED_KIND, RAG_GEOSIM_SCALE_KM, RAG_HYBRID_ALPHA, RAG_INDEX_DIR
from wineclimate.rag.envsim import envsim_cosine
from wineclimate.rag.geosim import geosim_score_from_km, haversine_km
from wineclimate.rag.schemas import KnowledgePassage, Pathway

logger = logging.getLogger(__name__)

_EMBED_STATE: dict[str, Any] = {}

_SOURCE_WEIGHTS: dict[str, float] = {
    "jones_2012_climate_maturity_groupings.json": 1.25,
    "ssp_scenarios_climate.md": 1.3,
    "literature:": 1.2,
    "slice:": 1.15,
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _literature_future_boost(doc: dict[str, Any]) -> float:
    """Prefer literature tagged or scored as future forecast (horizon ≥ 2020)."""
    boost = 1.0
    tags = doc.get("tags") or []
    if "future_forecast" in tags:
        boost *= 1.4
    text = str(doc.get("text") or "")
    if text:
        from wineclimate.rag.literature_filters import future_forecast_score

        boost *= 1.0 + 0.35 * future_forecast_score("", text)
    if "candidate_journal" in tags:
        boost *= 1.25
    elif text and "**Venue**:" in text:
        from wineclimate.rag.literature_journals import candidate_journal_boost

        for line in text.splitlines():
            if line.strip().startswith("- **Venue**:"):
                venue = line.split(":", 1)[-1].strip()
                boost *= candidate_journal_boost(venue)
                break
    return boost


def _doc_to_passage(d: dict[str, Any], *, score: float, **extra: Any) -> KnowledgePassage:
    ev = d.get("evidence_n")
    return KnowledgePassage(
        id=d["id"],
        pathway=d["pathway"],
        source=d["source"],
        content=d["text"][:1200],
        score=round(float(score), 4),
        source_weight=_source_weight(str(d.get("source", "")), str(d.get("pathway", ""))),
        evidence_n=int(ev) if ev is not None else None,
        tags=list(d.get("tags") or []),
        **extra,
    )


def _source_weight(source: str, pathway: str) -> float:
    if source.startswith("slice:"):
        return _SOURCE_WEIGHTS["slice:"]
    if source.startswith("literature:"):
        return _SOURCE_WEIGHTS["literature:"]
    if "ssp_scenarios_climate" in source:
        return _SOURCE_WEIGHTS["ssp_scenarios_climate.md"]
    return _SOURCE_WEIGHTS.get(source, 1.0)


class RagIndex:
    """In-memory hybrid index."""

    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self.ids: list[str] = []
        self._bm25 = None
        self._dense: np.ndarray | None = None
        self._embed_kind: str = "hash"
        self._envsim_features: np.ndarray | None = None
        self._envsim_indices: list[int] = []
        self._geo_indices: list[int] = []
        self._geo_latlon: np.ndarray | None = None

    def add_documents(self, raw_chunks: list[dict[str, Any]], *, id_prefix: str = "") -> None:
        for i, ch in enumerate(raw_chunks):
            doc_id = f"{id_prefix}{ch.get('pathway', 'doc')}:{len(self.documents)}"
            self.ids.append(doc_id)
            self.documents.append(
                {
                    "id": doc_id,
                    "text": ch["text"],
                    "pathway": ch.get("pathway", "context"),
                    "source": ch.get("source", "unknown"),
                    "tags": ch.get("tags") or [],
                    "slice_key": ch.get("slice_key"),
                    "feature_vector": ch.get("feature_vector"),
                    "lat": ch.get("lat"),
                    "lon": ch.get("lon"),
                    "evidence_n": ch.get("evidence_n"),
                }
            )
        self._invalidate()

    def _invalidate(self) -> None:
        self._bm25 = None
        self._dense = None
        self._envsim_features = None
        self._envsim_indices = []
        self._geo_indices = []
        self._geo_latlon = None

    def build(self) -> None:
        if not self.documents:
            return
        try:
            from rank_bm25 import BM25Okapi

            corpus = [_tokenize(d["text"]) for d in self.documents]
            self._bm25 = BM25Okapi(corpus)
        except ImportError:
            logger.warning("rank_bm25 not installed; BM25 scores will be zero")
            self._bm25 = None

        texts = [d["text"] for d in self.documents]
        self._dense, self._embed_kind = _embed_matrix(texts, fit=True)

        env_rows: list[np.ndarray] = []
        self._envsim_indices = []
        geo_coords: list[tuple[float, float]] = []
        self._geo_indices = []
        for i, d in enumerate(self.documents):
            fv = d.get("feature_vector")
            if fv is not None and d.get("pathway") in ("envsim", "geosim"):
                self._envsim_indices.append(i)
                env_rows.append(np.array(fv, dtype=float))
            lat, lon = d.get("lat"), d.get("lon")
            if lat is not None and lon is not None and d.get("pathway") == "geosim":
                self._geo_indices.append(i)
                geo_coords.append((float(lat), float(lon)))
        if env_rows:
            self._envsim_features = np.vstack(env_rows)
        else:
            self._envsim_features = None
        if geo_coords:
            self._geo_latlon = np.array(geo_coords, dtype=float)
        else:
            self._geo_latlon = None

    def _bm25_scores(self, query: str) -> np.ndarray:
        n = len(self.documents)
        if self._bm25 is None:
            return np.zeros(n, dtype=float)
        tokens = _tokenize(query)
        if not tokens:
            return np.zeros(n, dtype=float)
        return np.array(self._bm25.get_scores(tokens), dtype=float)

    def _dense_scores(self, query: str) -> np.ndarray:
        n = len(self.documents)
        if self._dense is None or n == 0:
            return np.zeros(n, dtype=float)
        qv, _ = _embed_matrix([query], fit=False)
        qv = qv[0]
        norms = np.linalg.norm(self._dense, axis=1) * np.linalg.norm(qv)
        norms = np.where(norms < 1e-9, 1e-9, norms)
        return (self._dense @ qv) / norms

    def search(
        self,
        query: str,
        *,
        pathway: Pathway | None = None,
        top_k: int = 3,
        exclude_ids: set[str] | None = None,
    ) -> list[KnowledgePassage]:
        if not self.documents:
            return []
        if self._bm25 is None and self._dense is None:
            self.build()

        bm = self._bm25_scores(query)
        de = self._dense_scores(query)
        bm_n = _normalize(bm)
        de_n = _normalize(de)
        alpha = RAG_HYBRID_ALPHA
        hybrid = alpha * bm_n + (1.0 - alpha) * de_n

        ranked: list[tuple[float, int]] = []
        for i, score in enumerate(hybrid):
            doc = self.documents[i]
            if pathway and doc.get("pathway") != pathway:
                continue
            if exclude_ids and doc["id"] in exclude_ids:
                continue
            sw = _source_weight(str(doc.get("source", "")), str(doc.get("pathway", "")))
            boost = (
                _literature_future_boost(doc)
                if str(doc.get("source", "")).startswith("literature:")
                else 1.0
            )
            ranked.append((float(score) * sw * boost, i))
        ranked.sort(key=lambda x: x[0], reverse=True)

        out: list[KnowledgePassage] = []
        for score, i in ranked[:top_k]:
            out.append(_doc_to_passage(self.documents[i], score=score))
        return out

    def search_geosim(
        self,
        lat: float,
        lon: float,
        *,
        query: str | None = None,
        top_k: int = 3,
        text_weight: float = 0.25,
    ) -> list[KnowledgePassage]:
        """Rank geosim-pathway docs by Haversine distance (literature study sites)."""
        if self._geo_latlon is None or len(self._geo_indices) == 0:
            if query:
                return self.search(query, pathway="geosim", top_k=top_k)
            return []

        if self._bm25 is None and self._dense is None:
            self.build()

        text_scores: np.ndarray | None = None
        if query and text_weight > 0:
            bm = _normalize(self._bm25_scores(query))
            de = _normalize(self._dense_scores(query))
            text_scores = RAG_HYBRID_ALPHA * bm + (1.0 - RAG_HYBRID_ALPHA) * de

        ranked: list[tuple[float, float, int]] = []
        for j, doc_i in enumerate(self._geo_indices):
            dlat, dlon = self._geo_latlon[j]
            km = haversine_km(lat, lon, dlat, dlon)
            geo = geosim_score_from_km(km, scale_km=RAG_GEOSIM_SCALE_KM)
            score = geo
            if text_scores is not None:
                score = (1.0 - text_weight) * geo + text_weight * float(text_scores[doc_i])
            d = self.documents[doc_i]
            sw = _source_weight(str(d.get("source", "")), str(d.get("pathway", "")))
            boost = (
                _literature_future_boost(d)
                if str(d.get("source", "")).startswith("literature:")
                else 1.0
            )
            ranked.append((float(score) * sw * boost, km, doc_i))
        ranked.sort(key=lambda x: x[0], reverse=True)

        out: list[KnowledgePassage] = []
        for score, km, i in ranked[:top_k]:
            out.append(
                _doc_to_passage(
                    self.documents[i],
                    score=score,
                    geosim_km=round(km, 1),
                )
            )
        return out

    def search_envsim(
        self,
        query_vector: np.ndarray,
        *,
        exclude_slice_key: tuple[str, str, str] | None = None,
        top_k: int = 3,
    ) -> list[KnowledgePassage]:
        """EnvSim: cosine similarity on calibration slices + literature env vectors."""
        if self._envsim_features is None or len(self._envsim_indices) == 0:
            return self.search(
                "compatible growing season climate calibration wine region",
                pathway="envsim",
                top_k=top_k,
            )

        sims = envsim_cosine(query_vector, self._envsim_features)
        ranked: list[tuple[float, int]] = []
        for j, sim in enumerate(sims):
            doc_i = self._envsim_indices[j]
            d = self.documents[doc_i]
            if exclude_slice_key and d.get("slice_key") == exclude_slice_key:
                continue
            sw = _source_weight(str(d.get("source", "")), str(d.get("pathway", "")))
            ranked.append((float(sim) * sw, doc_i))
        ranked.sort(key=lambda x: x[0], reverse=True)

        out: list[KnowledgePassage] = []
        for score, i in ranked[:top_k]:
            d = self.documents[i]
            out.append(
                _doc_to_passage(
                    d,
                    score=score,
                    envsim_score=round(score, 4),
                )
            )
        return out

    def save(self, directory: Path | None = None) -> Path:
        directory = directory or RAG_INDEX_DIR
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "index.pkl"
        with path.open("wb") as f:
            pickle.dump(
                {
                    "documents": self.documents,
                    "ids": self.ids,
                    "embed_kind": self._embed_kind,
                    "embed_state": _EMBED_STATE.copy(),
                },
                f,
            )
        meta = directory / "meta.txt"
        meta.write_text(f"n_docs={len(self.documents)}\n", encoding="utf-8")
        logger.info("Saved RAG index to %s (%s docs)", path, len(self.documents))
        return path

    @classmethod
    def load(cls, directory: Path | None = None) -> RagIndex:
        directory = directory or RAG_INDEX_DIR
        path = directory / "index.pkl"
        if not path.is_file():
            raise FileNotFoundError(path)
        idx = cls()
        with path.open("rb") as f:
            data = pickle.load(f)
        idx.documents = data["documents"]
        idx.ids = data.get("ids", [d["id"] for d in idx.documents])
        idx._embed_kind = data.get("embed_kind", "hash")
        saved = data.get("embed_state")
        if isinstance(saved, dict):
            _EMBED_STATE.clear()
            _EMBED_STATE.update(saved)
        idx.build()
        return idx


def embed_texts(texts: list[str], *, fit: bool = False) -> np.ndarray:
    """Embed texts using the same vectorizer / model as the RAG index (for attention fusion)."""
    mat, _ = _embed_matrix(texts, fit=fit)
    return mat


def _normalize(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return scores
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi - lo < 1e-12:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def _embed_matrix(texts: list[str], *, fit: bool) -> tuple[np.ndarray, str]:
    kind = _EMBED_STATE.get("kind", "")
    if fit or not kind:
        kind = _resolve_embed_kind()
        _EMBED_STATE["kind"] = kind

    if kind == "sentence_transformers":
        model = _EMBED_STATE.get("model")
        if model is None:
            model = _load_sentence_transformer()
            _EMBED_STATE["model"] = model
        emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb, dtype=float), kind

    if kind == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer

        if fit or "vectorizer" not in _EMBED_STATE:
            vec = TfidfVectorizer(max_features=512, stop_words="english")
            corpus = _EMBED_STATE.get("tfidf_corpus") or texts
            _EMBED_STATE["vectorizer"] = vec.fit(corpus if fit else texts)
            if fit:
                _EMBED_STATE["tfidf_corpus"] = list(texts)
        vec = _EMBED_STATE["vectorizer"]
        mat = vec.transform(texts).toarray()
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1e-9, norms)
        return mat / norms, kind

    dim = int(_EMBED_STATE.get("hash_dim", 384))
    out = np.zeros((len(texts), dim), dtype=float)
    for i, t in enumerate(texts):
        for tok in _tokenize(t):
            h = hash(tok) % dim
            out[i, h] += 1.0
        n = np.linalg.norm(out[i])
        if n > 1e-9:
            out[i] /= n
    return out, "hash"


_VALID_EMBED_KINDS = frozenset({"tfidf", "hash", "sentence_transformers"})


def _load_sentence_transformer():
    """Load ST model; torchvision image ops are unused for text RAG."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*torchvision.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*image Python extension.*",
            category=UserWarning,
        )
        from sentence_transformers import SentenceTransformer
        from config import RAG_EMBED_MODEL

        return SentenceTransformer(RAG_EMBED_MODEL)


def _resolve_embed_kind() -> str:
    forced = (RAG_EMBED_KIND or "").strip().lower()
    if forced in _VALID_EMBED_KINDS:
        if forced == "sentence_transformers":
            try:
                _load_sentence_transformer()
                return "sentence_transformers"
            except Exception as exc:
                logger.warning(
                    "RAG_EMBED_KIND=sentence_transformers failed (%s); falling back to tfidf",
                    exc,
                )
        else:
            return forced

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: F401

        return "tfidf"
    except ImportError:
        return "hash"


def build_index(
    *,
    rebuild: bool = False,
    directory: Path | None = None,
) -> RagIndex:
    from wineclimate.data.world.loaders import load_historical_climate
    from wineclimate.rag.chunking import build_prompt_bank_chunks
    from wineclimate.rag.slice_index import build_slice_documents

    directory = directory or RAG_INDEX_DIR
    path = directory / "index.pkl"
    if path.is_file() and not rebuild:
        return RagIndex.load(directory)

    idx = RagIndex()
    pb = build_prompt_bank_chunks()
    idx.add_documents(pb, id_prefix="pb:")
    from wineclimate.rag.literature_corpus import chunk_literature_entries

    lit = chunk_literature_entries(hist_df=load_historical_climate("ssp126"))
    if lit:
        idx.add_documents(lit, id_prefix="lit:")
        logger.info("RAG literature corpus: %s chunks indexed", len(lit))
    slices = build_slice_documents()
    idx.add_documents(slices, id_prefix="sl:")
    idx.build()
    idx.save(directory)
    try:
        from wineclimate.rag.retriever import get_rag_index

        get_rag_index.cache_clear()
    except Exception:
        pass
    return idx

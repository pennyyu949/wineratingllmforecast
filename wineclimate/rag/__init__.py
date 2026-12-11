"""RAG retrieval for wine climate forecasting (GROVE-inspired)."""
from wineclimate.rag.fusion import attention_fuse_passages, build_fusion_query
from wineclimate.rag.prompt_integration import format_structured_retrieval_bundle, rank_and_select_for_prompt
from wineclimate.rag.retriever import format_retrieval_bundle, retrieve_for_forecast
from wineclimate.rag.schemas import KnowledgePassage, RetrievalBundle
from wineclimate.rag.store import RagIndex, build_index

__all__ = [
    "KnowledgePassage",
    "RetrievalBundle",
    "RagIndex",
    "build_index",
    "retrieve_for_forecast",
    "format_retrieval_bundle",
]

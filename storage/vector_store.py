"""VectorStore: Milvus wrapper for fine-grained (Refine) retrieval.

Three-level LTM collections mirror the HSM-LCR hierarchy:
  sentences   — finest granularity, used in the Refine step
  paragraphs  — mid-level, used for cross-paragraph evidence fusion
  chapters    — coarsest, used as backup when Neo4j focus returns nothing

A CircuitBreaker protects every Milvus call so a downed vector store
degrades gracefully (empty results) instead of crashing the pipeline.
"""

from __future__ import annotations

from typing import List
import logging

from config.settings import settings
from storage.resilience import CircuitBreaker

logger = logging.getLogger(__name__)


class VectorStore:
    """Multi-level Milvus wrapper.

    Collections are loaded lazily on first use so the constructor never
    blocks the FastAPI startup.
    """

    def __init__(self) -> None:
        self._breaker = CircuitBreaker(
            failure_threshold=5, recovery_timeout=30.0, name="milvus"
        )
        self._connected = False

    # ── connection ────────────────────────────────────────────────────────

    def _ensure_connected(self) -> None:
        if self._connected:
            return
        from pymilvus import connections  # lazy import
        connections.connect(
            alias="default",
            host=settings.MILVUS_HOST,
            port=settings.MILVUS_PORT,
        )
        self._connected = True
        logger.info("Connected to Milvus at %s:%s", settings.MILVUS_HOST, settings.MILVUS_PORT)

    def _get_collection(self, name: str):
        from pymilvus import Collection  # lazy import
        self._ensure_connected()
        coll = Collection(name)
        coll.load()
        return coll

    # ── public interface ──────────────────────────────────────────────────

    def refine_search(
        self,
        target_paragraph_ids: List[str],
        query_embedding: list,
        top_k: int = 10,
    ) -> List[str]:
        """Find the top-k sentence-level evidence chunks within given paragraphs.

        Args:
            target_paragraph_ids: Paragraph ids from the Focus step (Neo4j).
            query_embedding: Sentence-level query vector.
            top_k: Max chunks to return.

        Returns:
            List of evidence text strings.
        """
        if not target_paragraph_ids:
            logger.warning("refine_search called with empty paragraph_ids")
            return []

        def _search() -> List[str]:
            coll = self._get_collection(settings.MILVUS_COLLECTION_SENTENCES)
            expr = f"paragraph_id in {target_paragraph_ids!r}"
            results = coll.search(
                data=[query_embedding],
                anns_field="embedding",
                param={"metric_type": "IP", "params": {"nprobe": 10}},
                limit=top_k,
                expr=expr,
                output_fields=["text", "paragraph_id"],
            )
            if not results:
                return []
            return [hit.entity.get("text") or "" for hit in results[0]]

        try:
            evidence = self._breaker.call(_search)
            logger.info("VectorStore returned %d evidence chunks", len(evidence))
            return evidence
        except RuntimeError as exc:
            logger.error("VectorStore circuit breaker blocked call: %s", exc)
            return []
        except Exception as exc:
            logger.error("VectorStore search failed: %s", exc)
            return []

    def chapter_search(
        self,
        query_embedding: list,
        top_k: int = 3,
    ) -> List[str]:
        """Fallback chapter-level search (used when Neo4j focus returns nothing)."""

        def _search() -> List[str]:
            coll = self._get_collection(settings.MILVUS_COLLECTION_CHAPTERS)
            results = coll.search(
                data=[query_embedding],
                anns_field="embedding",
                param={"metric_type": "IP", "params": {"nprobe": 5}},
                limit=top_k,
                output_fields=["chapter_id"],
            )
            if not results:
                return []
            return [hit.entity.get("chapter_id") or "" for hit in results[0]]

        try:
            return self._breaker.call(_search)
        except Exception as exc:
            logger.error("VectorStore chapter_search failed: %s", exc)
            return []

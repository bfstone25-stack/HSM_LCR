
"""VectorStore: Milvus wrapper for fine-grained retrieval.

VectorStore is responsible for **refine** step:
- Restrict search to paragraph ids selected in the focus step.
- Retrieve the most relevant textual chunks (sentences / spans) as evidence.
"""

from __future__ import annotations

from typing import List
import logging

from pymilvus import connections, Collection

from config.settings import settings

logger = logging.getLogger(__name__)


class VectorStore:
    """Thin wrapper around Milvus collection.

    The collection schema is assumed to contain:
    - `paragraph_id` (scalar field, e.g., string or int)
    - `text` (scalar field, the raw text)
    - `embedding` (vector field)
    """

    def __init__(self) -> None:
        # Establish connection on initialization.
        connections.connect(
            alias="default",
            host=settings.MILVUS_HOST,
            port=settings.MILVUS_PORT,
        )
        logger.info(
            "Connected to Milvus at %s:%s",
            settings.MILVUS_HOST,
            settings.MILVUS_PORT,
        )

        self.collection = Collection(settings.MILVUS_COLLECTION)
        self.collection.load()
        logger.info("Milvus collection '%s' loaded", settings.MILVUS_COLLECTION)

    def refine_search(
        self,
        target_paragraph_ids: List[str],
        query_embedding: list,
        top_k: int = 10,
    ) -> List[str]:
        """Fine-grained vector search within a paragraph subset.

        Args:
            target_paragraph_ids: Candidate paragraphs from GraphStore.
            query_embedding: Query embedding vector (sentence-level).
            top_k: Max number of textual chunks to return.

        Returns:
            List of evidence texts (strings).
        """
        if not target_paragraph_ids:
            logger.warning("VectorStore.refine_search called with empty paragraph_ids")
            return []

        # Milvus expression language for filtering by paragraph_id.
        # NOTE: adjust this for your actual schema type (string/int).
        expr = f"paragraph_id in {target_paragraph_ids!r}"
        search_params = {"metric_type": "L2", "params": {"nprobe": 10}}

        logger.info(
            "Searching Milvus with filter=%s top_k=%d", expr, top_k
        )

        results = self.collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["text", "paragraph_id"],
        )

        if not results:
            logger.warning("Milvus search returned no results")
            return []

        hits = results[0]
        evidences: List[str] = []
        for hit in hits:
            text = hit.entity.get("text")  # type: ignore[assignment]
            evidences.append(text)
            logger.debug(
                "Milvus hit para_id=%s distance=%.4f",
                hit.entity.get("paragraph_id"),
                hit.distance,
            )

        logger.info("VectorStore returned %d evidence chunks", len(evidences))
        return evidences

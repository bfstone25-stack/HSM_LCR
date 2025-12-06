
"""GraphStore: Neo4j wrapper for hierarchical document structure.

The GraphStore is responsible for **focus** (coarse-grained) retrieval:
- Given a document id and a query embedding, find the most relevant chapters / paragraphs.
- Downstream components will then perform fine-grained vector search inside those ranges.
"""

from __future__ import annotations

from typing import List
import logging

from neo4j import GraphDatabase, Driver

from config.settings import settings

logger = logging.getLogger(__name__)


class GraphStore:
    """Thin wrapper around Neo4j driver.

    This class hides Cypher details and provides a clean, typed interface:
    - `focus_query` returns candidate paragraph ids that should be searched in vector DB.
    """

    def __init__(self) -> None:
        self._driver: Driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )
        logger.info("GraphStore initialized with %s", settings.NEO4J_URI)

    def close(self) -> None:
        """Close the underlying Neo4j driver."""
        self._driver.close()
        logger.info("GraphStore connection closed.")

    def focus_query(
        self,
        doc_id: str,
        query_summary_embedding: list,
        top_k: int = 3,
    ) -> List[str]:
        """Coarse-grained focus step.

        Args:
            doc_id: Logical document identifier.
            query_summary_embedding: Embedding vector (e.g., chapter-level) of the query.
            top_k: Number of top chapters to consider.

        Returns:
            List of paragraph ids that belong to the top-k chapters.
        """

        # NOTE: This query assumes:
        # - Document nodes (:Document {id}) exist.
        # - Document -> Chapter -> Paragraph relationships exist.
        # - Chapter nodes have an `embedding` property (vector).
        cypher = """
        MATCH (d:Document {id: $doc_id})-[:HAS_CHAPTER]->(c:Chapter)
        WITH c, vector.similarity.cosine(c.embedding, $embedding) AS score
        ORDER BY score DESC
        LIMIT $top_k
        MATCH (c)-[:HAS_PARA]->(p:Paragraph)
        RETURN p.id AS paragraph_id, c.title AS chapter_title, score
        """

        paragraph_ids: List[str] = []
        with self._driver.session() as session:
            result = session.run(
                cypher,
                doc_id=doc_id,
                embedding=query_summary_embedding,
                top_k=top_k,
            )
            for record in result:
                logger.info(
                    "Focus hit chapter=%s score=%.4f para_id=%s",
                    record["chapter_title"],
                    record["score"],
                    record["paragraph_id"],
                )
                paragraph_ids.append(record["paragraph_id"])

        # De-duplicate just in case
        unique_ids = sorted(set(paragraph_ids))
        logger.info("Focus produced %d unique paragraph ids", len(unique_ids))
        return unique_ids

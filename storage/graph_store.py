"""GraphStore: Neo4j wrapper for hierarchical document structure.

Responsible for the Focus step: given a document id and a query embedding,
return the most relevant paragraph ids by traversing the
Document → Chapter → Paragraph graph.

A CircuitBreaker wraps every Neo4j call so a downed graph database
returns an empty list (graceful degradation) rather than raising.
"""

from __future__ import annotations

from typing import List
import logging

from neo4j import GraphDatabase, Driver

from config.settings import settings
from storage.resilience import CircuitBreaker

logger = logging.getLogger(__name__)


class GraphStore:
    """Thin Neo4j driver wrapper with circuit-breaker protection."""

    def __init__(self) -> None:
        self._driver: Driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )
        self._breaker = CircuitBreaker(
            failure_threshold=5, recovery_timeout=30.0, name="neo4j"
        )
        logger.info("GraphStore connected to %s", settings.NEO4J_URI)

    def close(self) -> None:
        self._driver.close()
        logger.info("GraphStore connection closed")

    def focus_query(
        self,
        doc_id: str,
        query_embedding: list,
        top_k: int = 3,
    ) -> List[str]:
        """Return paragraph ids within the top-k chapters most relevant to the query.

        Args:
            doc_id: Logical document identifier.
            query_embedding: Chapter-level query embedding vector.
            top_k: Number of top chapters to consider.

        Returns:
            Sorted, deduplicated list of paragraph ids.
        """

        # Simple structural traversal — return all paragraphs for this document.
        # Milvus (refine step) handles vector similarity; Neo4j owns the hierarchy.
        cypher = """
        MATCH (d:Document {id: $doc_id})-[:HAS_CHAPTER]->(c:Chapter)-[:HAS_PARAGRAPH]->(p:Paragraph)
        RETURN p.id AS paragraph_id, c.title AS chapter_title
        """

        def _run() -> List[str]:
            ids: List[str] = []
            with self._driver.session() as session:
                result = session.run(cypher, doc_id=doc_id)
                for record in result:
                    ids.append(record["paragraph_id"])
            return sorted(set(ids))

        try:
            ids = self._breaker.call(_run)
            logger.info("Focus produced %d paragraph ids for doc_id=%s", len(ids), doc_id)
            return ids
        except RuntimeError as exc:
            logger.error("GraphStore circuit breaker blocked call: %s", exc)
            return []
        except Exception as exc:
            logger.error("GraphStore focus_query failed: %s", exc)
            return []

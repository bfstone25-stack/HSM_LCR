
"""LCR workflow orchestration using LangGraph.

This module encodes the fixed 3-stage pipeline:

    Focus  ->  Refine  ->  Integrate

- Focus   : use GraphStore (Neo4j) to narrow down relevant paragraphs.
- Refine  : use VectorStore (Milvus) to retrieve fine-grained evidence.
- Integrate: (placeholder) use HSA model to integrate WM + LTM.
"""

from __future__ import annotations

from typing import List, TypedDict, Dict, Any
import logging

from langgraph.graph import StateGraph, END
from sentence_transformers import SentenceTransformer

from config.settings import settings
from storage.graph_store import GraphStore
from storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


class LCRState(TypedDict, total=False):
    """State container passed through the LangGraph workflow.

    Fields:
        doc_id: logical document identifier.
        query: user query in natural language.
        query_embedding: embedding of the query.
        target_para_ids: focused paragraph ids from GraphStore.
        retrieved_evidence: evidence texts from VectorStore.
        final_answer: answer string (placeholder for HSA model output).
    """

    doc_id: str
    query: str
    query_embedding: List[float]
    target_para_ids: List[str]
    retrieved_evidence: List[str]
    final_answer: str


class EmbeddingClient:
    """Simple singleton wrapper around SentenceTransformer.

    In production you would typically move this behind a model-serving
    layer (e.g., Triton / Ray Serve) or at least broadcast to workers.
    """

    _model: SentenceTransformer | None = None

    @classmethod
    def encode(cls, text: str) -> List[float]:
        if cls._model is None:
            logger.info("Loading embedding model '%s'...", settings.EMBEDDING_MODEL_PATH)
            cls._model = SentenceTransformer(settings.EMBEDDING_MODEL_PATH)
        embedding = cls._model.encode(text, show_progress_bar=False)
        return embedding.tolist()


class LCRFixedPlanner:
    """Fixed planner implementing the 3-stage LCR pipeline."""

    def __init__(self) -> None:
        self._graph_store = GraphStore()
        self._vector_store = VectorStore()

    # --------------- Pipeline nodes ----------------
    def focus_node(self, state: LCRState) -> Dict[str, Any]:
        """Stage 1: Focus (coarse-grained)."""
        query = state["query"]
        doc_id = state["doc_id"]
        logger.info("Focus stage started | doc_id=%s query=%s", doc_id, query)

        q_emb = EmbeddingClient.encode(query)
        paragraph_ids = self._graph_store.focus_query(doc_id, q_emb)

        if not paragraph_ids:
            logger.warning("Focus stage returned no paragraph ids.")

        return {
            "query_embedding": q_emb,
            "target_para_ids": paragraph_ids,
        }

    def refine_node(self, state: LCRState) -> Dict[str, Any]:
        """Stage 2: Refine (fine-grained)."""
        logger.info("Refine stage started")
        targets = state.get("target_para_ids", [])
        q_emb = state["query_embedding"]

        evidence = self._vector_store.refine_search(
            target_paragraph_ids=targets,
            query_embedding=q_emb,
        )
        logger.info("Refine stage retrieved %d evidence chunks", len(evidence))
        return {"retrieved_evidence": evidence}

    def integrate_node(self, state: LCRState) -> Dict[str, Any]:
        """Stage 3: Integrate (HSA model placeholder)."""
        logger.info("Integrate stage started")
        evidence = state.get("retrieved_evidence", [])
        query = state["query"]

        # TODO: Replace this simulated answer with a call to your HSA model.
        simulated_answer = (
            f"[Simulated HSA Answer] Based on {len(evidence)} evidence chunks, "
            f"this is a placeholder answer for query: {query!r}."
        )

        logger.debug("Integrate produced answer: %s", simulated_answer)
        return {"final_answer": simulated_answer}


# ----------------------------------------------------------------------
# Graph construction helper
# ----------------------------------------------------------------------

def build_lcr_workflow():
    """Compile the LangGraph LCR workflow.

    Returns:
        A compiled, callable LangGraph graph which exposes `.invoke(state)`.
    """
    planner = LCRFixedPlanner()
    graph = StateGraph(LCRState)

    # Register nodes
    graph.add_node("focus", planner.focus_node)
    graph.add_node("refine", planner.refine_node)
    graph.add_node("integrate", planner.integrate_node)

    # Fixed edges: focus -> refine -> integrate -> END
    graph.set_entry_point("focus")
    graph.add_edge("focus", "refine")
    graph.add_edge("refine", "integrate")
    graph.add_edge("integrate", END)

    compiled = graph.compile()
    logger.info("LCR workflow graph compiled.")
    return compiled

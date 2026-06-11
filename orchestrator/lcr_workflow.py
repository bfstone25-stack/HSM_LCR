"""LCR workflow: Focus → Refine → Integrate via LangGraph.

Each stage is a LangGraph node.  The pipeline is deterministic (no
conditional routing) but wraps every node in:
  - Prometheus stage-latency histogram
  - OpenTelemetry span (no-op when tracing is disabled)

Focus     — Neo4j coarse-grained chapter/paragraph selection
Refine    — Milvus fine-grained sentence retrieval
Integrate — HSA model call (placeholder; swap in real call when ready)
"""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict
import logging

from langgraph.graph import StateGraph, END

from config.settings import settings
from observability.monitor import track_stage, get_tracer
from storage.graph_store import GraphStore
from storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


# ── Workflow state ────────────────────────────────────────────────────────────

class LCRState(TypedDict, total=False):
    doc_id: str
    query: str
    query_embedding: List[float]
    target_para_ids: List[str]
    retrieved_evidence: List[str]
    final_answer: str


# ── Embedding client (lazy singleton) ────────────────────────────────────────

class _EmbeddingClient:
    _model = None  # lazy-loaded on first call

    @classmethod
    def encode(cls, text: str) -> List[float]:
        if cls._model is None:
            from sentence_transformers import SentenceTransformer  # lazy import
            logger.info("Loading embedding model '%s'", settings.EMBEDDING_MODEL_NAME)
            cls._model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME, device="cpu")
        return cls._model.encode(text, show_progress_bar=False).tolist()


# ── Answer synthesis (LLM or template) ───────────────────────────────────────

def _synthesize(query: str, evidence: list) -> str:
    """Produce an answer from query + evidence.

    Uses Claude (claude-haiku-4-5-20251001) when ANTHROPIC_API_KEY is set.
    Falls back to a structured evidence summary otherwise.
    """
    if not evidence:
        return f"No relevant evidence found for: {query}"

    if settings.ANTHROPIC_API_KEY:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
            context = "\n\n".join(f"[{i+1}] {e}" for i, e in enumerate(evidence[:5]))
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=512,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Using only the evidence below, answer the question concisely.\n\n"
                        f"Evidence:\n{context}\n\n"
                        f"Question: {query}"
                    ),
                }],
            )
            return msg.content[0].text
        except Exception as exc:
            logger.warning("LLM call failed (%s); falling back to template", exc)

    # Template fallback — no API key required
    top = evidence[0][:400]
    rest = f" (+{len(evidence)-1} more passages)" if len(evidence) > 1 else ""
    return f"[Evidence summary{rest}]\n\n{top}"


# ── Pipeline nodes ────────────────────────────────────────────────────────────

class LCRFixedPlanner:
    """Implements the three pipeline stages as LangGraph node functions."""

    def __init__(self) -> None:
        self._graph_store = GraphStore()
        self._vector_store = VectorStore()

    def focus_node(self, state: LCRState) -> Dict[str, Any]:
        """Stage 1: Focus — coarse paragraph selection via Neo4j."""
        tracer = get_tracer()
        with tracer.start_as_current_span("lcr.focus") as span:
            span.set_attribute("doc_id", state.get("doc_id", ""))
            with track_stage("focus"):
                q_emb = _EmbeddingClient.encode(state["query"])
                para_ids = self._graph_store.focus_query(state["doc_id"], q_emb)

                # Fallback to chapter-level vector search if graph returns nothing
                if not para_ids:
                    logger.warning("Focus: Neo4j returned no paragraphs; falling back to Milvus chapter search")
                    para_ids = self._vector_store.chapter_search(q_emb)

                logger.info("Focus: %d paragraph ids selected", len(para_ids))
                span.set_attribute("para_count", len(para_ids))

        return {"query_embedding": q_emb, "target_para_ids": para_ids}

    def refine_node(self, state: LCRState) -> Dict[str, Any]:
        """Stage 2: Refine — fine-grained sentence evidence from Milvus."""
        tracer = get_tracer()
        with tracer.start_as_current_span("lcr.refine") as span:
            with track_stage("refine"):
                evidence = self._vector_store.refine_search(
                    target_paragraph_ids=state.get("target_para_ids", []),
                    query_embedding=state["query_embedding"],
                )
                logger.info("Refine: %d evidence chunks retrieved", len(evidence))
                span.set_attribute("evidence_count", len(evidence))

        return {"retrieved_evidence": evidence}

    def integrate_node(self, state: LCRState) -> Dict[str, Any]:
        """Stage 3: Integrate — synthesize evidence into a final answer.

        If ANTHROPIC_API_KEY is set, calls Claude (claude-haiku-4-5-20251001)
        with the retrieved evidence as context.
        Falls back to a structured evidence summary when no key is available.
        """
        tracer = get_tracer()
        with tracer.start_as_current_span("lcr.integrate") as span:
            with track_stage("integrate"):
                evidence: list = state.get("retrieved_evidence", [])
                query: str = state["query"]
                answer = _synthesize(query, evidence)
                span.set_attribute("answer_length", len(answer))
                span.set_attribute("evidence_used", len(evidence))

        return {"final_answer": answer}


# ── Graph factory ─────────────────────────────────────────────────────────────

def build_lcr_workflow():
    """Compile and return the LangGraph LCR workflow.

    Returns a callable that accepts an LCRState dict and returns an
    updated LCRState dict.  Build once at startup and reuse.
    """
    planner = LCRFixedPlanner()
    graph = StateGraph(LCRState)

    graph.add_node("focus", planner.focus_node)
    graph.add_node("refine", planner.refine_node)
    graph.add_node("integrate", planner.integrate_node)

    graph.set_entry_point("focus")
    graph.add_edge("focus", "refine")
    graph.add_edge("refine", "integrate")
    graph.add_edge("integrate", END)

    compiled = graph.compile()
    logger.info("LCR workflow compiled: focus → refine → integrate")
    return compiled


"""FastAPI serving layer for HSM-LCR.

Exposes a single `/predict` endpoint that:
- Accepts (doc_id, query).
- Runs the LCR workflow.
- Returns a final answer + simple trace information.

Includes:
- Simple Redis-based caching for focus results (optional).
"""

from __future__ import annotations

from typing import Dict, Any
import json
import hashlib
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import redis

from config.settings import settings
from orchestrator.lcr_workflow import build_lcr_workflow

logger = logging.getLogger(__name__)

app = FastAPI(title="HSM-LCR Inference Engine", version="0.1.0")


class QueryRequest(BaseModel):
    """Request body for /predict."""

    doc_id: str
    query: str


# Redis client (for result caching)
redis_client = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)

# Pre-compile the LCR workflow graph once at startup
lcr_app = build_lcr_workflow()


def _make_cache_key(doc_id: str, query: str, stage: str) -> str:
    raw = f"{doc_id}:{query}:{stage}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


@app.post("/predict")
async def predict(req: QueryRequest) -> Dict[str, Any]:
    """Main prediction endpoint.

    In a more advanced setup you would:
    - Add authentication / rate limiting.
    - Log structured traces to an observability backend.
    """
    logger.info("Received /predict request doc_id=%s", req.doc_id)

    # Check for cached focus results (optional optimization)
    focus_key = _make_cache_key(req.doc_id, req.query, "focus")
    cached_target_ids = redis_client.get(focus_key)

    initial_state: Dict[str, Any] = {
        "doc_id": req.doc_id,
        "query": req.query,
    }
    if cached_target_ids is not None:
        try:
            initial_state["target_para_ids"] = json.loads(cached_target_ids)
            logger.info("Reusing cached target_para_ids for doc_id=%s", req.doc_id)
        except json.JSONDecodeError:
            logger.warning("Failed to decode cached target_para_ids; ignoring cache.")

    try:
        result_state = lcr_app.invoke(initial_state)
    except Exception as exc:
        logger.exception("LCR workflow failed: %s", exc)
        raise HTTPException(status_code=500, detail="LCR workflow execution failed.") from exc

    # Write focus stage result to cache for future calls
    target_para_ids = result_state.get("target_para_ids", [])
    if target_para_ids:
        redis_client.setex(focus_key, 3600, json.dumps(target_para_ids))

    return {
        "answer": result_state.get("final_answer", ""),
        "trace": {
            "focused_paragraphs": len(target_para_ids),
            "retrieved_evidence_count": len(result_state.get("retrieved_evidence", [])),
        },
    }

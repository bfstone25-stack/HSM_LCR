"""Smoke tests — validate core logic without requiring external services.

These tests are the CI gate.  They must:
- Not connect to Neo4j, Milvus, Redis, or load real ML models
- Run in under 30 seconds
- Be deterministic
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ── Settings ───────────────────────────────────────────────────────────────

def test_settings_load():
    from config.settings import settings

    assert settings.NEO4J_URI
    assert settings.MILVUS_HOST
    assert settings.REDIS_URL
    assert settings.EMBEDDING_MODEL_NAME
    assert isinstance(settings.RATE_LIMIT_REQUESTS, int)


# ── Circuit breaker ────────────────────────────────────────────────────────

def test_circuit_breaker_passes_calls():
    from storage.resilience import CircuitBreaker

    cb = CircuitBreaker(failure_threshold=3, recovery_timeout=60.0, name="test")
    assert cb.call(lambda: 42) == 42
    assert cb.state == "closed"


def test_circuit_breaker_opens_after_threshold():
    from storage.resilience import CircuitBreaker

    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=60.0, name="test")
    for _ in range(2):
        with pytest.raises(RuntimeError):
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))

    assert cb.state == "open"
    with pytest.raises(RuntimeError, match="OPEN"):
        cb.call(lambda: 1)


def test_circuit_breaker_recovers_after_timeout():
    import time
    from storage.resilience import CircuitBreaker

    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01, name="test")
    with pytest.raises(RuntimeError):
        cb.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert cb.state == "open"

    time.sleep(0.02)
    assert cb.call(lambda: "ok") == "ok"
    assert cb.state == "closed"


# ── Document segmentation (pure Python, no external deps) ─────────────────

def test_segment_single_chapter():
    from etl.doc_processor import segment_document

    result = segment_document("doc-001", "Hello world.\nThis is a test.\n\nSecond paragraph.")
    assert len(result["chapters"]) >= 1
    assert len(result["paragraphs"]) >= 1


def test_segment_multi_chapter():
    from etl.doc_processor import segment_document

    text = "Chapter 1 Introduction\nSome text here.\n\nChapter 2 Methods\nMore text."
    result = segment_document("doc-002", text)
    assert len(result["chapters"]) == 2


def test_sentence_ids_are_unique():
    from etl.doc_processor import segment_document

    result = segment_document("doc-003", "Sentence one. Sentence two.\n\nParagraph two.")
    ids = [s["sentence_id"] for s in result["sentences"]]
    assert len(ids) == len(set(ids)), "sentence_ids must be unique"


# ── API module imports cleanly (no crash) ─────────────────────────────────

def test_api_imports_without_crash():
    """Verify serving.api can be imported without connecting to any service."""
    # Patch the heavy startup calls so import doesn't hang or crash
    with patch("orchestrator.lcr_workflow.GraphStore"), \
         patch("orchestrator.lcr_workflow.VectorStore"):
        import serving.api  # noqa: F401  — just verifying no ImportError


# ── API health endpoint ────────────────────────────────────────────────────

def test_health_returns_ok():
    from fastapi.testclient import TestClient

    mock_redis = AsyncMock()
    mock_redis.get = AsyncMock(return_value=None)
    mock_redis.setex = AsyncMock()
    mock_redis.aclose = AsyncMock()

    mock_workflow = MagicMock()
    mock_workflow.invoke = MagicMock(return_value={
        "final_answer": "answer",
        "target_para_ids": ["p1"],
        "retrieved_evidence": ["evidence"],
    })

    with patch("serving.api.aioredis") as mock_aioredis, \
         patch("serving.api.build_lcr_workflow", return_value=mock_workflow), \
         patch("serving.api.start_metrics_server"), \
         patch("serving.api.get_tracer", return_value=MagicMock()):
        mock_aioredis.Redis.from_url.return_value = mock_redis

        from serving.api import app
        app.state.redis = mock_redis
        app.state.lcr_app = mock_workflow

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json() == {"status": "ok"}
            assert "x-request-id" in response.headers


# ── Training pipeline ──────────────────────────────────────────────────────

def test_build_pairs_from_sample():
    """build_pairs derives (sentence, paragraph) pairs without ML deps."""
    from training.finetune_embedder import build_pairs

    train_pairs, eval_pairs, paragraphs = build_pairs("data/sample.txt")
    assert len(train_pairs) > 0
    assert len(eval_pairs) >= 4
    assert len(paragraphs) > 0
    sent, para = train_pairs[0]
    assert sent in para  # each sentence belongs to its parent paragraph

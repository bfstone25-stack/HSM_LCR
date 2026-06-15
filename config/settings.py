"""Global configuration for HSM-LCR.

All values are read from environment variables; a .env file is supported
for local development.  Kubernetes injects the same vars via Secrets/ConfigMaps.
"""

from __future__ import annotations

try:
    from pydantic_settings import BaseSettings  # pydantic v2
except ImportError:
    from pydantic import BaseSettings  # pydantic v1 fallback


class Settings(BaseSettings):
    # ── Storage: Neo4j (hierarchical document graph) ──────────────────────
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "password"

    # ── Storage: Milvus (multi-level LTM vector store) ────────────────────
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: str = "19530"
    MILVUS_COLLECTION_SENTENCES: str = "sentences"
    MILVUS_COLLECTION_PARAGRAPHS: str = "paragraphs"
    MILVUS_COLLECTION_CHAPTERS: str = "chapters"

    # ── Storage: Redis (working-memory cache) ─────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"   # DB 0 = hsm-lcr

    # ── Model ──────────────────────────────────────────────────────────────
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    HSA_INFERENCE_URL: str = "http://hsa-service:8000/generate"

    # ── Security ───────────────────────────────────────────────────────────
    # Comma-separated list of valid API keys.
    # Leave empty to run in dev mode (no auth required).
    API_KEYS: str = ""
    RATE_LIMIT_REQUESTS: int = 20       # max calls per window per IP
    RATE_LIMIT_WINDOW_SECONDS: int = 60

    # ── Observability ──────────────────────────────────────────────────────
    METRICS_PORT: int = 8001             # Prometheus scrape port
    OTEL_ENDPOINT: str = "http://localhost:4317"   # shared-infra jaeger
    OTEL_SERVICE_NAME: str = "hsm-lcr"
    ENABLE_TRACING: bool = False         # set True when Jaeger is available

    # ── LLM (optional — enables real answers in integrate_node) ───────────
    # Set to your Anthropic API key to get actual LLM responses.
    # Leave empty to use the template fallback (no API call needed).
    ANTHROPIC_API_KEY: str = ""

    # ── ETL ────────────────────────────────────────────────────────────────
    RAW_DATA_DIR: str = "./data/raw"

    # ── Training (MLflow experiment tracking + model registry) ────────────
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"   # shared-infra mlflow
    MLFLOW_EXPERIMENT: str = "hsm-lcr"
    FINETUNED_MODEL_DIR: str = "./models_store/finetuned-embedder"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

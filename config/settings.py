"""
Global configuration for the HSM-LCR engine.

This module centralizes all configuration so that:
- Local development can use sensible defaults.
- Production can override values via environment variables / .env / K8s secrets.
"""

import os
from pydantic import BaseSettings


class Settings(BaseSettings):
    """
    Application-wide configuration.

    In real deployment:
    - A `.env` file may be mounted for local dev
    - Kubernetes can inject environment variables
    """

    # ============================================================
    # --- Graph store (Neo4j) ---
    # ============================================================
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "password")

    # ============================================================
    # --- Vector store (Milvus) ---
    # Three collections for multi-level LTM (sent/para/chapter)
    # ============================================================
    MILVUS_HOST: str = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT: str = os.getenv("MILVUS_PORT", "19530")

    # Sentence-level collection
    MILVUS_COLLECTION_SENTENCES: str = os.getenv(
        "MILVUS_COLLECTION_SENTENCES", 
        "sentences"
    )

    # Paragraph-level collection
    MILVUS_COLLECTION_PARAGRAPHS: str = os.getenv(
        "MILVUS_COLLECTION_PARAGRAPHS", 
        "paragraphs"
    )

    # Chapter-level collection
    MILVUS_COLLECTION_CHAPTERS: str = os.getenv(
        "MILVUS_COLLECTION_CHAPTERS", 
        "chapters"
    )

    # ============================================================
    # --- Redis (optional: short-term WM cache approximation) ---
    # ============================================================
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    # ============================================================
    # --- Embedding model ---
    # Used in ETL + online encoding
    # Replaced PATH with NAME for SentenceTransformer
    # ============================================================
    EMBEDDING_MODEL_NAME: str = os.getenv(
        "EMBEDDING_MODEL_NAME", 
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    # ============================================================
    # --- Raw Data Folder for downloads ---
    # ============================================================
    RAW_DATA_DIR: str = os.getenv("RAW_DATA_DIR", "./data/raw")

    # ============================================================
    # --- HSA / future model endpoints ---
    # ============================================================
    HSA_INFERENCE_URL: str = os.getenv(
        "HSA_INFERENCE_URL", 
        "http://hsa-service:8000/generate"
    )

    class Config:
        # Optional .env file for local development
        env_file = ".env"


# Singleton-style settings instance
settings = Settings()

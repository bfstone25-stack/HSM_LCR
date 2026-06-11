"""Lightweight ETL — ingest a text document into Neo4j + Milvus.

No Spark required.  Uses sentence-transformers directly for embeddings.

Usage:
    python scripts/ingest.py --file data/sample.txt --doc-id doc-001
    python scripts/ingest.py --file /path/to/paper.txt --doc-id paper-hsm

Prerequisites (must be running):
    docker compose up -d
    python scripts/create_milvus_collections.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from neo4j import GraphDatabase
from pymilvus import connections, Collection
from sentence_transformers import SentenceTransformer

from config.settings import settings
from etl.doc_processor import segment_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

MODEL_NAME = settings.EMBEDDING_MODEL_NAME
BATCH_SIZE = 64


def _embed(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """Embed a list of texts in batches, return list of float lists."""
    vecs = model.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=False, normalize_embeddings=True)
    return vecs.tolist()


# ── Neo4j write ────────────────────────────────────────────────────────────────

def write_to_neo4j(driver, doc_id: str, segments: dict) -> None:
    logger.info("Writing document structure to Neo4j …")
    with driver.session() as s:
        s.run("MERGE (:Document {id: $id})", id=doc_id)

        for ch in segments["chapters"]:
            s.run("""
                MATCH (d:Document {id: $doc_id})
                MERGE (c:Chapter {id: $chapter_id})
                  SET c.title = $title, c.index = $idx
                MERGE (d)-[:HAS_CHAPTER]->(c)
            """, doc_id=doc_id, chapter_id=ch["chapter_id"],
                 title=ch["chapter_title"], idx=ch["chapter_index"])

        for p in segments["paragraphs"]:
            s.run("""
                MATCH (c:Chapter {id: $chapter_id})
                MERGE (p:Paragraph {id: $paragraph_id})
                  SET p.index = $idx, p.preview = $preview
                MERGE (c)-[:HAS_PARAGRAPH]->(p)
            """, chapter_id=p["chapter_id"], paragraph_id=p["paragraph_id"],
                 idx=p["paragraph_index"], preview=p["text"][:200])

        for sent in segments["sentences"]:
            s.run("""
                MATCH (p:Paragraph {id: $paragraph_id})
                MERGE (s:Sentence {id: $sentence_id})
                  SET s.index = $idx
                MERGE (p)-[:HAS_SENTENCE]->(s)
            """, paragraph_id=sent["paragraph_id"], sentence_id=sent["sentence_id"],
                 idx=sent["sentence_index"])

    logger.info("Neo4j: %d chapters, %d paragraphs, %d sentences",
                len(segments["chapters"]), len(segments["paragraphs"]), len(segments["sentences"]))


# ── Milvus write ───────────────────────────────────────────────────────────────

def write_to_milvus(doc_id: str, segments: dict, embeddings: dict) -> None:
    """Insert precomputed embeddings into Milvus.

    Embeddings must be computed BEFORE the gRPC connection is opened —
    pymilvus's gRPC threads deadlock with torch on macOS if torch
    initializes after grpc.
    """
    logger.info("Writing vectors to Milvus …")

    chapters = segments["chapters"]
    if chapters:
        Collection("chapters").insert([
            [c["chapter_id"] for c in chapters],
            [doc_id] * len(chapters),
            [c["chapter_title"] for c in chapters],
            embeddings["chapters"],
        ])
        logger.info("Milvus: inserted %d chapter vectors", len(chapters))

    paragraphs = segments["paragraphs"]
    if paragraphs:
        Collection("paragraphs").insert([
            [p["paragraph_id"] for p in paragraphs],
            [doc_id] * len(paragraphs),
            [p["chapter_id"] for p in paragraphs],
            [p["text"][:4000] for p in paragraphs],
            embeddings["paragraphs"],
        ])
        logger.info("Milvus: inserted %d paragraph vectors", len(paragraphs))

    sentences = segments["sentences"]
    if sentences:
        Collection("sentences").insert([
            [s["sentence_id"] for s in sentences],
            [doc_id] * len(sentences),
            [s["paragraph_id"] for s in sentences],
            [s["text"][:4000] for s in sentences],
            embeddings["sentences"],
        ])
        logger.info("Milvus: inserted %d sentence vectors", len(sentences))

    # Flush so data is searchable immediately
    for name in ("chapters", "paragraphs", "sentences"):
        Collection(name).flush()

    logger.info("Milvus flush done — data is now searchable.")


# ── Main ──────────────────────────────────────────────────────────────────────

def ingest(file_path: str, doc_id: str) -> None:
    text = Path(file_path).read_text(encoding="utf-8")
    segments = segment_document(doc_id, text)

    if not segments["paragraphs"]:
        logger.warning("No paragraphs found — check document format.")
        return

    logger.info("Segments: %d chapters / %d paragraphs / %d sentences",
                len(segments["chapters"]), len(segments["paragraphs"]), len(segments["sentences"]))

    # Embeddings FIRST — torch must initialize before any gRPC connection
    # (pymilvus gRPC threads deadlock torch init on macOS otherwise).
    logger.info("Loading embedding model '%s' …", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    logger.info("Computing embeddings …")
    embeddings = {
        "chapters":   _embed(model, [c["text"] for c in segments["chapters"]]) if segments["chapters"] else [],
        "paragraphs": _embed(model, [p["text"] for p in segments["paragraphs"]]) if segments["paragraphs"] else [],
        "sentences":  _embed(model, [s["text"] for s in segments["sentences"]]) if segments["sentences"] else [],
    }
    logger.info("Embeddings done.")

    # Neo4j
    driver = GraphDatabase.driver(
        settings.NEO4J_URI, auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD)
    )
    write_to_neo4j(driver, doc_id, segments)
    driver.close()

    # Milvus
    connections.connect("default", host=settings.MILVUS_HOST, port=settings.MILVUS_PORT)
    write_to_milvus(doc_id, segments, embeddings)

    logger.info("\n✓ Ingestion complete for doc_id='%s'", doc_id)
    logger.info("  You can now query:  POST /reason  {\"doc_id\": \"%s\", \"query\": \"...\"}", doc_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a text document into HSM-LCR")
    parser.add_argument("--file",   required=True, help="Path to plain-text document")
    parser.add_argument("--doc-id", required=True, help="Logical document identifier")
    args = parser.parse_args()
    ingest(args.file, args.doc_id)

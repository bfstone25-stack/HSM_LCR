"""
All-in-one ETL pipeline for HSM-LCR.

Responsibilities:
- Download raw text from a URL.
- Segment into hierarchical units:
    Document -> Chapter -> Paragraph -> Sentence
- Compute embeddings for:
    - Chapters (level 3)
    - Paragraphs (level 2)
    - Sentences (level 1)
- Write structure to Neo4j (hierarchical graph).
- Write vectors to Milvus (multi-level memory).

Assumptions:
- Raw documents are plain text (UTF-8).
- Neo4j and Milvus are already running and schemas are created.
- Spark is available, but used mainly as a convenient parallel
  embedding engine; per-document scale is assumed.

Config is taken from `config.settings.settings`, e.g.:

    settings.NEO4J_URI
    settings.NEO4J_USER
    settings.NEO4J_PASSWORD
    settings.MILVUS_HOST
    settings.MILVUS_PORT
    settings.MILVUS_COLLECTION_SENTENCES
    settings.MILVUS_COLLECTION_PARAGRAPHS
    settings.MILVUS_COLLECTION_CHAPTERS
    settings.EMBEDDING_MODEL_NAME (optional)

You MUST adapt collection names / schemas to your own Milvus setup.
"""

from __future__ import annotations

from typing import List, Dict, Any
import hashlib
import logging
import re
from pathlib import Path

import requests
import pandas as pd

# Heavy ETL dependencies are imported lazily inside ETLPipeline so that
# the pure segmentation helpers (segment_document, _split_* functions)
# can be imported and tested without Spark, Neo4j, or Milvus present.
from config.settings import settings

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Embedding UDF (Spark pandas UDF — only used inside ETLPipeline)
# ---------------------------------------------------------------------------
def compute_embeddings_batch(text_series: pd.Series) -> pd.Series:
    """Pandas UDF to compute embeddings in Spark workers.

    Uses SentenceTransformer with a configurable model name/path.
    This is executed on Spark workers, so imports are local.
    """
    from sentence_transformers import SentenceTransformer  # type: ignore[import]

    model_name = getattr(
        settings,
        "EMBEDDING_MODEL_NAME",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    model = SentenceTransformer(model_name)
    embeddings = model.encode(text_series.tolist(), show_progress_bar=False)
    return pd.Series(embeddings.tolist())


# ---------------------------------------------------------------------------
# Helper functions: downloading & segmentation
# ---------------------------------------------------------------------------

def download_text(url: str, dest_path: Path) -> Path:
    """Download raw text from URL into dest_path.

    Very simple: assumes the URL returns UTF-8 text.
    You can extend this for HTML/PDF parsing if needed.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, dest_path)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    text = resp.text
    dest_path.write_text(text, encoding="utf-8")
    logger.info("Downloaded %d characters.", len(text))
    return dest_path


def _split_into_chapters(raw_text: str) -> List[Dict[str, Any]]:
    """Basic chapter splitter.

    Heuristics:
    - Split on lines that look like 'Chapter 1', 'CHAPTER I', etc.
    - If nothing matches, treat the whole document as a single chapter.

    Returns:
        List of dicts: [{ "chapter_index", "chapter_title", "chapter_text" }, ...]
    """
    lines = raw_text.splitlines()
    chapter_indices = []
    pattern = re.compile(r"^\s*(Chapter\s+\d+.*|CHAPTER\s+\w+.*)$")

    for idx, line in enumerate(lines):
        if pattern.match(line):
            chapter_indices.append(idx)

    chapters: List[Dict[str, Any]] = []

    if not chapter_indices:
        # Single chapter fallback
        chapters.append({
            "chapter_index": 0,
            "chapter_title": "Chapter 1",
            "chapter_text": raw_text.strip(),
        })
        return chapters

    # Multi-chapter case
    chapter_indices.append(len(lines))  # sentinel
    for i in range(len(chapter_indices) - 1):
        start = chapter_indices[i]
        end = chapter_indices[i + 1]
        title = lines[start].strip()
        text_block = "\n".join(lines[start + 1:end]).strip()
        chapters.append({
            "chapter_index": i,
            "chapter_title": title if title else f"Chapter {i+1}",
            "chapter_text": text_block,
        })

    return chapters


def _split_into_paragraphs(chapter_text: str) -> List[str]:
    """Split chapter text into paragraphs.

    Simple heuristic: split on 2+ newlines.
    """
    paras = re.split(r"\n\s*\n+", chapter_text.strip())
    # Remove tiny / empty paragraphs
    paras = [p.strip() for p in paras if p.strip()]
    return paras


def _split_into_sentences(paragraph_text: str) -> List[str]:
    """Split paragraph text into sentences.

    Simple regex that respects '.', '!', '?', and their common variants.
    This is intentionally lightweight and dependency-free.

    You can replace this with spaCy or NLTK if you want higher quality.
    """
    # Normalize whitespace
    text = " ".join(paragraph_text.split())
    if not text:
        return []
    # Split on sentence-ending punctuation
    sentences = re.split(r"(?<=[.!?。！？])\s+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def segment_document(doc_id: str, raw_text: str) -> Dict[str, List[Dict[str, Any]]]:
    """Segment raw text into chapter / paragraph / sentence levels.

    Returns:
        {
            "chapters": [...],
            "paragraphs": [...],
            "sentences": [...]
        }
    """
    chapters_meta = _split_into_chapters(raw_text)

    chapters: List[Dict[str, Any]] = []
    paragraphs: List[Dict[str, Any]] = []
    sentences: List[Dict[str, Any]] = []

    for ch in chapters_meta:
        ch_idx = ch["chapter_index"]
        ch_title = ch["chapter_title"]
        ch_text = ch["chapter_text"]

        chapter_id = f"{doc_id}-ch-{ch_idx}"
        chapters.append({
            "doc_id": doc_id,
            "chapter_id": chapter_id,
            "chapter_index": ch_idx,
            "chapter_title": ch_title,
            "text": ch_text,
        })

        paras = _split_into_paragraphs(ch_text)
        for p_idx, p_text in enumerate(paras):
            paragraph_id = f"{chapter_id}-para-{p_idx}"
            paragraphs.append({
                "doc_id": doc_id,
                "chapter_id": chapter_id,
                "chapter_title": ch_title,
                "paragraph_id": paragraph_id,
                "paragraph_index": p_idx,
                "text": p_text,
            })

            sents = _split_into_sentences(p_text)
            for s_idx, s_text in enumerate(sents):
                sentence_id = f"{paragraph_id}-sent-{s_idx}"
                sentences.append({
                    "doc_id": doc_id,
                    "chapter_id": chapter_id,
                    "chapter_title": ch_title,
                    "paragraph_id": paragraph_id,
                    "paragraph_index": p_idx,
                    "sentence_id": sentence_id,
                    "sentence_index": s_idx,
                    "text": s_text,
                })

    return {
        "chapters": chapters,
        "paragraphs": paragraphs,
        "sentences": sentences,
    }


# ---------------------------------------------------------------------------
# ETL Pipeline
# ---------------------------------------------------------------------------

class ETLPipeline:
    """End-to-end ETL process for HSM-LCR documents.

    Typical usage:

        etl = ETLPipeline()
        etl.process_from_url(
            url="https://example.com/my_long_text.txt",
            doc_id="doc-001",
        )
    """

    def __init__(self) -> None:
        # Lazy imports keep ETLPipeline out of the serving/test import path
        from pyspark.sql import SparkSession
        from pyspark.sql.functions import pandas_udf, col  # noqa: F401
        from pyspark.sql.types import ArrayType, FloatType  # noqa: F401
        from neo4j import GraphDatabase
        from pymilvus import connections, Collection  # noqa: F401

        # Spark session
        self.spark = (
            SparkSession.builder.appName("HSM-LCR-ETL")
            .config("spark.neo4j.bolt.url", settings.NEO4J_URI)
            .config("spark.neo4j.bolt.user", settings.NEO4J_USER)
            .config("spark.neo4j.bolt.password", settings.NEO4J_PASSWORD)
            .getOrCreate()
        )
        logger.info("SparkSession for ETL initialized.")

        # Neo4j driver
        self.neo4j_driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )

        # Milvus connection (lazy-use pattern, but we can connect up front)
        self.milvus_host = settings.MILVUS_HOST
        self.milvus_port = settings.MILVUS_PORT
        self.coll_sent = settings.MILVUS_COLLECTION_SENTENCES
        self.coll_para = settings.MILVUS_COLLECTION_PARAGRAPHS
        self.coll_chap = settings.MILVUS_COLLECTION_CHAPTERS

    # ------------------------------------------------------------------ #
    # Public entry points
    # ------------------------------------------------------------------ #

    def process_from_url(self, url: str, doc_id: str) -> None:
        """Download from URL, then process the local file."""
        raw_dir = getattr(settings, "RAW_DATA_DIR", "./data/raw")
        dest_path = Path(raw_dir) / f"{doc_id}.txt"
        download_text(url, dest_path)
        self.process_from_file(dest_path, doc_id)

    def process_from_file(self, file_path: str | Path, doc_id: str) -> None:
        """Main ETL entry: process an existing local text file."""
        file_path = Path(file_path)
        logger.info("Starting ETL for doc_id=%s file=%s", doc_id, file_path)
        raw_text = file_path.read_text(encoding="utf-8")

        segments = segment_document(doc_id, raw_text)
        chapters = segments["chapters"]
        paragraphs = segments["paragraphs"]
        sentences = segments["sentences"]

        if not paragraphs:
            logger.warning("No paragraphs parsed for doc_id=%s", doc_id)
        if not sentences:
            logger.warning("No sentences parsed for doc_id=%s", doc_id)

        # Create Spark DataFrames from Python lists
        df_chapters = self.spark.createDataFrame(chapters)
        df_paragraphs = self.spark.createDataFrame(paragraphs)
        df_sentences = self.spark.createDataFrame(sentences)

        # Compute embeddings for each level
        logger.info("Computing embeddings for chapters...")
        df_chapters_emb = df_chapters.withColumn(
            "embedding", compute_embeddings_batch(col("text"))
        )
        df_chapters_emb.cache()

        logger.info("Computing embeddings for paragraphs...")
        df_paragraphs_emb = df_paragraphs.withColumn(
            "embedding", compute_embeddings_batch(col("text"))
        )
        df_paragraphs_emb.cache()

        logger.info("Computing embeddings for sentences...")
        df_sentences_emb = df_sentences.withColumn(
            "embedding", compute_embeddings_batch(col("text"))
        )
        df_sentences_emb.cache()

        # Write graph structure to Neo4j
        self._write_to_neo4j(doc_id, chapters, paragraphs, sentences)

        # Write vectors to Milvus
        self._write_to_milvus_multi_level(
            df_chapters_emb,
            df_paragraphs_emb,
            df_sentences_emb,
        )

        logger.info("ETL finished for doc_id=%s", doc_id)

    # ------------------------------------------------------------------ #
    # Neo4j write logic
    # ------------------------------------------------------------------ #

    def _write_to_neo4j(
        self,
        doc_id: str,
        chapters: List[Dict[str, Any]],
        paragraphs: List[Dict[str, Any]],
        sentences: List[Dict[str, Any]],
    ) -> None:
        """Create / update hierarchical document graph in Neo4j."""
        logger.info("Writing document structure into Neo4j for doc_id=%s", doc_id)

        with self.neo4j_driver.session() as session:
            # Document node
            session.run(
                "MERGE (d:Document {id: $doc_id}) RETURN d",
                doc_id=doc_id,
            )

            # Chapters
            for ch in chapters:
                session.run(
                    """
                    MERGE (d:Document {id: $doc_id})
                    MERGE (c:Chapter {id: $chapter_id})
                    SET c.title = $chapter_title,
                        c.index = $chapter_index
                    MERGE (d)-[:HAS_CHAPTER]->(c)
                    """,
                    doc_id=ch["doc_id"],
                    chapter_id=ch["chapter_id"],
                    chapter_title=ch["chapter_title"],
                    chapter_index=ch["chapter_index"],
                )

            # Paragraphs
            for p in paragraphs:
                text_preview = p["text"][:200]
                session.run(
                    """
                    MERGE (c:Chapter {id: $chapter_id})
                    MERGE (p:Paragraph {id: $paragraph_id})
                    SET p.index = $paragraph_index,
                        p.text_preview = $text_preview
                    MERGE (c)-[:HAS_PARAGRAPH]->(p)
                    """,
                    chapter_id=p["chapter_id"],
                    paragraph_id=p["paragraph_id"],
                    paragraph_index=p["paragraph_index"],
                    text_preview=text_preview,
                )

            # Sentences
            for s in sentences:
                text_preview = s["text"][:200]
                session.run(
                    """
                    MERGE (p:Paragraph {id: $paragraph_id})
                    MERGE (s:Sentence {id: $sentence_id})
                    SET s.index = $sentence_index,
                        s.text_preview = $text_preview
                    MERGE (p)-[:HAS_SENTENCE]->(s)
                    """,
                    paragraph_id=s["paragraph_id"],
                    sentence_id=s["sentence_id"],
                    sentence_index=s["sentence_index"],
                    text_preview=text_preview,
                )

    # ------------------------------------------------------------------ #
    # Milvus write logic
    # ------------------------------------------------------------------ #

    def _write_to_milvus_multi_level(
        self,
        df_chapters,
        df_paragraphs,
        df_sentences,
    ) -> None:
        """Insert embeddings for chapters, paragraphs, sentences into Milvus.

        Assumes three collections with schemas like:

        - Chapters:   [chapter_id, doc_id, title, embedding]
        - Paragraphs: [paragraph_id, doc_id, chapter_id, text, embedding]
        - Sentences:  [sentence_id, doc_id, chapter_id, paragraph_id, text, embedding]

        You MUST ensure that your Milvus collections' fields
        match the insertion order below.
        """
        logger.info("Writing multi-level embeddings into Milvus...")

        from pymilvus import connections, Collection

        try:
            connections.connect(
                alias="default",
                host=self.milvus_host,
                port=self.milvus_port,
            )
        except Exception as exc:  # pragma: no cover
            logger.error("Milvus connection failed: %s", exc)
            return

        coll_chap = Collection(self.coll_chap)
        coll_para = Collection(self.coll_para)
        coll_sent = Collection(self.coll_sent)

        # Chapters
        if df_chapters.count() > 0:
            pdf_ch = df_chapters.select(
                "chapter_id", "doc_id", "chapter_title", "embedding"
            ).toPandas()
            entities_ch = [
                pdf_ch["chapter_id"].tolist(),
                pdf_ch["doc_id"].tolist(),
                pdf_ch["chapter_title"].tolist(),
                pdf_ch["embedding"].tolist(),
            ]
            coll_chap.insert(entities_ch)
            logger.info("Inserted %d chapter embeddings.", len(pdf_ch))

        # Paragraphs
        if df_paragraphs.count() > 0:
            pdf_p = df_paragraphs.select(
                "paragraph_id", "doc_id", "chapter_id", "text", "embedding"
            ).toPandas()
            entities_p = [
                pdf_p["paragraph_id"].tolist(),
                pdf_p["doc_id"].tolist(),
                pdf_p["chapter_id"].tolist(),
                pdf_p["text"].tolist(),
                pdf_p["embedding"].tolist(),
            ]
            coll_para.insert(entities_p)
            logger.info("Inserted %d paragraph embeddings.", len(pdf_p))

        # Sentences
        if df_sentences.count() > 0:
            pdf_s = df_sentences.select(
                "sentence_id", "doc_id", "chapter_id", "paragraph_id", "text", "embedding"
            ).toPandas()
            entities_s = [
                pdf_s["sentence_id"].tolist(),
                pdf_s["doc_id"].tolist(),
                pdf_s["paragraph_id"].tolist(),
                pdf_s["text"].tolist(),
                pdf_s["embedding"].tolist(),
            ]
            coll_sent.insert(entities_s)
            logger.info("Inserted %d sentence embeddings.", len(pdf_s))


# ---------------------------------------------------------------------------
# Optional: simple CLI usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="HSM-LCR ETL")
    parser.add_argument("--url", type=str, help="URL of raw text document")
    parser.add_argument("--file", type=str, help="Path to local text file")
    parser.add_argument("--doc-id", type=str, required=True, help="Logical document ID")

    args = parser.parse_args()

    etl = ETLPipeline()

    if args.url:
        etl.process_from_url(args.url, args.doc_id)
    elif args.file:
        etl.process_from_file(args.file, args.doc_id)
    else:
        raise SystemExit("You must provide either --url or --file.")

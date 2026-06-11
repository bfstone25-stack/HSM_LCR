"""Fine-tune the retrieval embedding model with MLflow tracking.

Production pattern: the training pipeline is a plain Python entrypoint
(callable from Airflow, Jenkins, or cron) and MLflow handles experiment
tracking, artifact storage, and the model registry.  Serving stays
decoupled — it just points EMBEDDING_MODEL_NAME at a registered model
directory once a run is promoted.

Method: contrastive fine-tuning (MultipleNegativesRankingLoss) on
(sentence, parent-paragraph) positive pairs derived from the corpus.
This tightens sentence→paragraph retrieval, which is exactly what the
Refine stage depends on.

Usage:
    python training/finetune_embedder.py --file data/sample.txt
    python training/finetune_embedder.py --file data/sample.txt --epochs 4

Prerequisites:
    docker compose up -d mlflow      (MLflow UI at http://localhost:5002)
"""

from __future__ import annotations

import argparse
import logging
import random
import tempfile
from pathlib import Path

import numpy as np

from config.settings import settings
from etl.doc_processor import segment_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

SEED = 42


# ── Data ──────────────────────────────────────────────────────────────────────

def build_pairs(file_path: str) -> tuple[list, list, list[str]]:
    """Build (sentence, parent-paragraph) positive pairs from a document.

    Returns (train_pairs, eval_pairs, paragraph_texts) where each pair is
    (sentence_text, paragraph_text) and eval pairs are held out for the
    retrieval-accuracy metric.
    """
    text = Path(file_path).read_text(encoding="utf-8")
    segments = segment_document("train-doc", text)

    para_text = {p["paragraph_id"]: p["text"] for p in segments["paragraphs"]}
    pairs = [
        (s["text"], para_text[s["paragraph_id"]])
        for s in segments["sentences"]
        if s["paragraph_id"] in para_text and len(s["text"].split()) >= 4
    ]

    rng = random.Random(SEED)
    rng.shuffle(pairs)
    n_eval = max(4, len(pairs) // 5)  # hold out ~20%
    eval_pairs, train_pairs = pairs[:n_eval], pairs[n_eval:]

    logger.info("Pairs: %d train / %d eval (%d paragraphs)",
                len(train_pairs), len(eval_pairs), len(para_text))
    return train_pairs, eval_pairs, list(para_text.values())


# ── Evaluation ────────────────────────────────────────────────────────────────

def retrieval_accuracy(model, eval_pairs: list, paragraph_texts: list[str]) -> float:
    """Accuracy@1: does each held-out sentence retrieve its own paragraph?"""
    if not eval_pairs:
        return 0.0
    sent_emb = model.encode([s for s, _ in eval_pairs],
                            normalize_embeddings=True, show_progress_bar=False)
    para_emb = model.encode(paragraph_texts,
                            normalize_embeddings=True, show_progress_bar=False)
    sims = np.asarray(sent_emb) @ np.asarray(para_emb).T   # cosine (normalized)
    hits = sum(
        1 for i, (_, gold_para) in enumerate(eval_pairs)
        if paragraph_texts[int(np.argmax(sims[i]))] == gold_para
    )
    return hits / len(eval_pairs)


# ── Training ──────────────────────────────────────────────────────────────────

def train(file_path: str, epochs: int, batch_size: int, lr: float) -> None:
    # torch must initialize before any gRPC client (same macOS constraint
    # as ingest.py) — training imports no gRPC, but keep torch first anyway.
    import torch
    from torch.utils.data import DataLoader
    from sentence_transformers import SentenceTransformer, InputExample, losses

    import mlflow

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    train_pairs, eval_pairs, paragraph_texts = build_pairs(file_path)
    if len(train_pairs) < batch_size:
        batch_size = max(2, len(train_pairs))
        logger.warning("Small corpus — reduced batch_size to %d", batch_size)

    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT)

    with mlflow.start_run() as run:
        logger.info("MLflow run: %s", run.info.run_id)
        mlflow.log_params({
            "base_model": settings.EMBEDDING_MODEL_NAME,
            "loss": "MultipleNegativesRankingLoss",
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "train_pairs": len(train_pairs),
            "eval_pairs": len(eval_pairs),
            "corpus": Path(file_path).name,
        })

        logger.info("Loading base model '%s' …", settings.EMBEDDING_MODEL_NAME)
        model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME, device="cpu")

        acc_before = retrieval_accuracy(model, eval_pairs, paragraph_texts)
        mlflow.log_metric("retrieval_acc_before", acc_before)
        logger.info("Retrieval accuracy@1 BEFORE: %.3f", acc_before)

        examples = [InputExample(texts=[s, p]) for s, p in train_pairs]
        loader = DataLoader(examples, shuffle=True, batch_size=batch_size)
        loss = losses.MultipleNegativesRankingLoss(model)

        warmup = max(1, int(len(loader) * epochs * 0.1))
        logger.info("Training: %d epochs × %d steps (warmup %d) …",
                    epochs, len(loader), warmup)
        model.fit(
            train_objectives=[(loader, loss)],
            epochs=epochs,
            warmup_steps=warmup,
            optimizer_params={"lr": lr},
            show_progress_bar=False,
        )

        acc_after = retrieval_accuracy(model, eval_pairs, paragraph_texts)
        mlflow.log_metric("retrieval_acc_after", acc_after)
        logger.info("Retrieval accuracy@1 AFTER:  %.3f  (Δ %+.3f)",
                    acc_after, acc_after - acc_before)

        # Save locally for serving, and into MLflow as the run artifact
        out_dir = Path(settings.FINETUNED_MODEL_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(out_dir))
        logger.info("Model saved to %s", out_dir)

        try:
            mlflow.sentence_transformers.log_model(
                model, artifact_path="model",
                registered_model_name="hsm-lcr-embedder",
            )
            logger.info("Registered in MLflow model registry as 'hsm-lcr-embedder'")
        except Exception as exc:
            # Registry needs the sentence_transformers flavor; fall back to raw artifacts
            logger.warning("Flavor log_model failed (%s); logging raw artifacts", exc)
            mlflow.log_artifacts(str(out_dir), artifact_path="model")

        logger.info("✓ Done. MLflow UI: %s  (run %s)",
                    settings.MLFLOW_TRACKING_URI, run.info.run_id)
        logger.info("  To serve this model:  EMBEDDING_MODEL_NAME=%s", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune the HSM-LCR embedding model")
    parser.add_argument("--file", default="data/sample.txt", help="Training corpus (plain text)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()
    train(args.file, args.epochs, args.batch_size, args.lr)

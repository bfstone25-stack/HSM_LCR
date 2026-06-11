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

def _pairs_from_text(doc_id: str, text: str) -> tuple[list, dict]:
    segments = segment_document(doc_id, text)
    para_text = {p["paragraph_id"]: p["text"] for p in segments["paragraphs"]}
    pairs = [
        (s["text"], para_text[s["paragraph_id"]])
        for s in segments["sentences"]
        if s["paragraph_id"] in para_text and len(s["text"].split()) >= 4
    ]
    return pairs, para_text


def build_pairs(
    file_path: str,
    corpus_dir: str | None = None,
    sample_files: int = 5,
    seed: int = SEED,
) -> tuple[list, list, list[str]]:
    """Build (sentence, parent-paragraph) positive pairs.

    Single-file mode: all pairs from `file_path`.
    Corpus mode: randomly sample `sample_files` documents from `corpus_dir`
    (production corpora are large — each daily run trains on a slice).

    Returns (train_pairs, eval_pairs, paragraph_texts); eval pairs are
    held out for the retrieval-accuracy metric.
    """
    rng = random.Random(seed)
    pairs: list = []
    all_paras: dict = {}

    if corpus_dir:
        files = sorted(Path(corpus_dir).glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No .txt files in {corpus_dir}")
        chosen = rng.sample(files, min(sample_files, len(files)))
        logger.info("Corpus mode: sampled %d/%d files from %s",
                    len(chosen), len(files), corpus_dir)
        for f in chosen:
            p, paras = _pairs_from_text(f.stem, f.read_text(encoding="utf-8"))
            pairs.extend(p)
            all_paras.update(paras)
    else:
        pairs, all_paras = _pairs_from_text("train-doc", Path(file_path).read_text(encoding="utf-8"))

    rng.shuffle(pairs)
    n_eval = max(4, len(pairs) // 5)  # hold out ~20%
    eval_pairs, train_pairs = pairs[:n_eval], pairs[n_eval:]

    logger.info("Pairs: %d train / %d eval (%d paragraphs)",
                len(train_pairs), len(eval_pairs), len(all_paras))
    return train_pairs, eval_pairs, list(all_paras.values())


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

def resolve_base_model(incremental: bool) -> str:
    """Incremental runs continue from the last fine-tuned checkpoint."""
    out_dir = Path(settings.FINETUNED_MODEL_DIR)
    if incremental and (out_dir / "config.json").exists():
        logger.info("Incremental mode: resuming from %s", out_dir)
        return str(out_dir)
    return settings.EMBEDDING_MODEL_NAME


def train(
    file_path: str,
    epochs: int,
    batch_size: int,
    lr: float,
    corpus_dir: str | None = None,
    sample_files: int = 5,
    incremental: bool = False,
    seed: int = SEED,
) -> None:
    # torch must initialize before any gRPC client (same macOS constraint
    # as ingest.py) — training imports no gRPC, but keep torch first anyway.
    import torch
    from torch.utils.data import DataLoader
    from sentence_transformers import SentenceTransformer, InputExample, losses

    import mlflow

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    train_pairs, eval_pairs, paragraph_texts = build_pairs(
        file_path, corpus_dir=corpus_dir, sample_files=sample_files, seed=seed
    )
    base_model = resolve_base_model(incremental)
    if len(train_pairs) < batch_size:
        batch_size = max(2, len(train_pairs))
        logger.warning("Small corpus — reduced batch_size to %d", batch_size)

    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT)

    with mlflow.start_run() as run:
        logger.info("MLflow run: %s", run.info.run_id)
        mlflow.log_params({
            "base_model": base_model,
            "incremental": incremental,
            "loss": "MultipleNegativesRankingLoss",
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "train_pairs": len(train_pairs),
            "eval_pairs": len(eval_pairs),
            "corpus": corpus_dir or Path(file_path).name,
            "sample_files": sample_files if corpus_dir else 1,
            "seed": seed,
        })

        logger.info("Loading base model '%s' …", base_model)
        model = SentenceTransformer(base_model, device="cpu")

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
    parser.add_argument("--corpus-dir", default=None,
                        help="Directory of .txt documents; a random slice is sampled per run")
    parser.add_argument("--sample-files", type=int, default=5,
                        help="Documents to sample from --corpus-dir per run")
    parser.add_argument("--incremental", action="store_true",
                        help="Resume from the last fine-tuned checkpoint instead of the base model")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Sampling seed (vary per run for different daily slices)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()
    train(args.file, args.epochs, args.batch_size, args.lr,
          corpus_dir=args.corpus_dir, sample_files=args.sample_files,
          incremental=args.incremental, seed=args.seed)

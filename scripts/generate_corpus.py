"""Generate a synthetic technical corpus for HSM-LCR load / training tests.

Produces data/corpus/doc_NNNN.txt files in the exact format that
etl.doc_processor.segment_document expects ("Chapter N Title" headings,
blank-line separated paragraphs), totalling roughly --size-mb megabytes.

The text is template-synthesized from a domain vocabulary — not natural
prose, but structurally and lexically rich enough for contrastive
embedding fine-tuning and retrieval pipeline load testing.

Usage:
    python scripts/generate_corpus.py --size-mb 1024          # ~1 GB
    python scripts/generate_corpus.py --size-mb 8 --seed 7    # quick test
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

OUT_DIR = Path("data/corpus")

SUBJECTS = [
    "the hierarchical sparse attention mechanism", "the multi-level memory fusion module",
    "the focus-refine-integrate controller", "the structure-aware attention mask",
    "the cross-layer residual propagation scheme", "the working-memory buffer",
    "the long-term key-value memory store", "the fusion gate parameter alpha",
    "the coupling strength parameter lambda", "the chapter-level summary index",
    "the sentence-level evidence retriever", "the paragraph aggregation layer",
    "the approximate nearest neighbor index", "the query embedding projector",
    "the retrieval scoring function", "the document hierarchy graph",
    "the sparse attention kernel", "the semantic abstraction ladder",
    "the evidence elevation pathway", "the reasoning chain verifier",
]
VERBS = [
    "reduces", "amplifies", "constrains", "propagates", "stabilizes", "modulates",
    "accelerates", "regularizes", "compresses", "elevates", "filters", "aligns",
    "reweights", "caches", "indexes", "fuses", "partitions", "prunes",
]
OBJECTS = [
    "quadratic attention complexity", "semantic dilution across abstraction levels",
    "long-chain reasoning failures", "spurious long-range attention hops",
    "token-level retrieval noise", "cross-document evidence conflicts",
    "memory access latency", "gradient instability during fine-tuning",
    "context window fragmentation", "redundant key-value cache entries",
    "inter-chapter dependency drift", "salience estimation variance",
    "retrieval precision at sentence granularity", "embedding space anisotropy",
    "positional encoding aliasing", "attention head redundancy",
]
MODIFIERS = [
    "under multi-document workloads", "for million-token inputs",
    "during the verification phase", "in early exploration phases",
    "across hierarchical granularities", "with negligible compute overhead",
    "when paired with structural locality masks", "in low-resource settings",
    "as sequence length grows", "without sacrificing recall",
    "according to ablation studies", "in production retrieval pipelines",
]
TOPICS = [
    "Sparse Attention Design", "Memory Fusion Dynamics", "Long-Chain Reasoning",
    "Hierarchical Indexing", "Evidence Retrieval", "Gradient Stability",
    "Context Compression", "Structural Masking", "Cross-Layer Coupling",
    "Latency Optimization", "Ablation Analysis", "Scaling Behavior",
]


def make_sentence(rng: random.Random) -> str:
    s = (f"{rng.choice(SUBJECTS).capitalize()} {rng.choice(VERBS)} "
         f"{rng.choice(OBJECTS)} {rng.choice(MODIFIERS)}.")
    return s


def make_paragraph(rng: random.Random) -> str:
    return " ".join(make_sentence(rng) for _ in range(rng.randint(3, 6)))


def make_document(rng: random.Random, doc_index: int) -> str:
    parts = []
    for ch in range(1, rng.randint(4, 8)):
        title = f"{rng.choice(TOPICS)} Part {ch}"
        parts.append(f"Chapter {ch} {title}\n")
        for _ in range(rng.randint(4, 8)):
            parts.append(make_paragraph(rng) + "\n")
    return "\n".join(parts)


def main(size_mb: int, seed: int) -> None:
    rng = random.Random(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    target_bytes = size_mb * 1024 * 1024
    written = 0
    doc_index = 0
    while written < target_bytes:
        doc = make_document(rng, doc_index)
        path = OUT_DIR / f"doc_{doc_index:05d}.txt"
        path.write_text(doc, encoding="utf-8")
        written += len(doc.encode("utf-8"))
        doc_index += 1
        if doc_index % 1000 == 0:
            print(f"  {doc_index} docs, {written / 1e6:.0f} MB")

    print(f"Done: {doc_index} documents, {written / 1e6:.0f} MB in {OUT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic HSM-LCR corpus")
    parser.add_argument("--size-mb", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.size_mb, args.seed)

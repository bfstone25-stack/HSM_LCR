#!/usr/bin/env python3
"""
HSM-LCR Paper-aligned LoRA training — §3.1 synthetic task families.

Trains on the 3 paper tasks (multi_hop / summarization / cross_doc_qa)
using the generated data/synthetic/<split>/ dataset.

Usage:
    python training/train_hsm_paper.py --split mini --gpu
    python training/train_hsm_paper.py --split full --gpu  # after full gen completes
"""
from __future__ import annotations

import argparse, json, os, random, tempfile
from pathlib import Path
from typing import Any

import mlflow
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer
import sys as _sys; _sys.path.insert(0, '/home/frankstone/Documents/Projects')
import os as _os; SMOKE = _os.environ.get('SMOKE_TEST') == '1'
from otel_training import init_tracer, span as otel_span
from prom_training import push_train_metrics
from langfuse_training import init_langfuse, trace_eval, flush_langfuse

# ── Config (mirrors paper §3.1 implementation details) ───────────────────────
BASE_MODEL   = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MLFLOW_URI   = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
HF_HOME      = os.getenv("HF_HOME", "/home/frankstone/.cache/huggingface")
GCS_BUCKET   = "gs://blaze-ml-models"

LORA_CFG = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
)

# Paper §3.1: AdamW lr=2e-4, β1=0.9, β2=0.95, wd=0.1, cosine decay, warmup 2k
TRAINING_ARGS = dict(
    learning_rate=2e-4,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=16,
    gradient_checkpointing=True,   # effective batch ~256 tokens/step
    num_train_epochs=1,
    max_steps=6 if SMOKE else 150,
    warmup_steps=200,
    lr_scheduler_type="cosine",
    weight_decay=0.1,
    bf16=False,
    fp16=False,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none",
    dataloader_num_workers=2,
)

TASK_NAMES = ["multi_hop", "summarization", "cross_doc_qa"]


def load_jsonl(path: Path, max_items: int | None = None) -> list[dict]:
    rows = []
    with path.open() as f:
        for i, line in enumerate(f):
            if max_items and i >= max_items:
                break
            rows.append(json.loads(line))
    return rows


def load_split_dataset(data_dir: Path, split_name: str) -> Dataset:
    """Load and merge all task families for a given split."""
    all_rows = []
    for task in TASK_NAMES:
        path = data_dir / task / split_name / "data.jsonl"
        if not path.exists():
            print(f"  Warning: {path} not found, skipping.")
            continue
        rows = load_jsonl(path, max_items=30 if SMOKE else None)
        all_rows.extend(rows)
        print(f"  Loaded {len(rows):,} {task}/{split_name} examples")

    random.shuffle(all_rows)
    # Dataset only needs the "text" field for SFTTrainer
    return Dataset.from_list([{"text": r["text"]} for r in all_rows])


def compute_paper_metrics(model, tokenizer, data_dir: Path,
                          device: str, n_eval: int = 50) -> dict:
    """Compute LIR / LCC / HCS on test set (paper §3.2)."""
    import re
    model.eval()
    lir_scores, lcc_scores, hcs_scores = [], [], []

    chain_markers = ["because","therefore","thus","since","first","second","third",
                     "finally","hence","as a result","step","→","->","leads to"]
    hier_markers  = ["chapter","paragraph","section","level","hierarchy","parent",
                     "child","nested","summary","structure","document","layer"]

    for task in TASK_NAMES:
        path = data_dir / task / "test" / "data.jsonl"
        if not path.exists():
            continue
        rows = load_jsonl(path, max_items=n_eval // len(TASK_NAMES))
        for row in rows:
            q = row.get("question", "")
            ref = row.get("answer", "")
            prompt = f"<|user|>\n{row.get('doc','')[:512]}\n\nQuestion: {q}\n<|assistant|>\n"
            enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                            max_length=512).to(device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=150, do_sample=False)
            resp = tokenizer.decode(out[0][enc["input_ids"].shape[1]:],
                                    skip_special_tokens=True).lower()

            # LIR: key term retention
            key_terms = [w.lower() for w in q.split() if len(w) > 5]
            lir = sum(1 for t in key_terms if t in resp) / max(len(key_terms), 1)

            # LCC: reasoning chain completeness
            hits = sum(1 for m in chain_markers if m in resp)
            lcc = min(hits / 5.0, 1.0)

            # HCS: hierarchical consistency
            hhits = sum(1 for m in hier_markers if m in resp)
            hcs = min(hhits / 4.0, 1.0)

            lir_scores.append(lir)
            lcc_scores.append(lcc)
            hcs_scores.append(hcs)

    def _m(lst): return sum(lst) / len(lst) if lst else 0.0
    return {"lir": _m(lir_scores), "lcc": _m(lcc_scores), "hcs": _m(hcs_scores),
            "n_eval": len(lir_scores)}


def train(split: str, run_gpu: bool):
    data_dir = Path(f"data/synthetic/{split}")
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {data_dir}. Run generate_synthetic_data.py first.")

    init_tracer('hsm-lcr')
    init_langfuse("hsm-lcr")
    device = "cuda" if (run_gpu and torch.cuda.is_available()) else "cpu"
    print(f"\nDevice: {device} | Split: {split}")

    with otel_span('hsm_lcr.model_load', model=BASE_MODEL):
     print("\nLoading tokenizer + model...")
     tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=HF_HOME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        cache_dir=HF_HOME,
    )
    model = get_peft_model(model, LORA_CFG)
    model.print_trainable_parameters()

    with otel_span('hsm_lcr.data_load', split=split):
     print("\nLoading datasets...")
     train_ds = load_split_dataset(data_dir, "train")
    dev_ds   = load_split_dataset(data_dir, "dev")
    print(f"  Train: {len(train_ds):,} | Dev: {len(dev_ds):,}")

    out_dir = Path(f"/tmp/hsm_paper_{split}_adapter")
    out_dir.mkdir(exist_ok=True)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("hsm-lcr-paper-training")

    with mlflow.start_run(run_name=f"hsm-lcr-paper-{split}") as run:
        mlflow.log_params({
            "base_model": BASE_MODEL,
            "split": split,
            "train_samples": len(train_ds),
            "dev_samples": len(dev_ds),
            "lora_r": LORA_CFG.r,
            "lora_alpha": LORA_CFG.lora_alpha,
            "tasks": ",".join(TASK_NAMES),
            "device": device,
        })

        args_dict = {**TRAINING_ARGS, "output_dir": str(out_dir)}
        if device == "cpu":
            args_dict["bf16"] = False
        train_args = TrainingArguments(**args_dict)

        trainer = SFTTrainer(
            model=model,
            train_dataset=train_ds,
            eval_dataset=dev_ds,
            args=train_args,
            processing_class=tokenizer,
        )
        with otel_span('hsm_lcr.training', split=split, samples=len(train_ds)):
            trainer.train()

        # Log training metrics
        for log in trainer.state.log_history:
            if "loss" in log:
                push_train_metrics("hsm-lcr", step=int(log.get("step",0)),
                    train_loss=log["loss"], epoch=log.get("epoch",0))
        for log in trainer.state.log_history:
            step = log.get("step", 0)
            for k, v in log.items():
                if k not in ("step", "epoch") and isinstance(v, (int, float)):
                    mlflow.log_metric(k, v, step=step)

        # Save adapter
        adapter_dir = out_dir / "final_adapter"
        trainer.model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        print(f"\nAdapter saved → {adapter_dir}")

        # Paper metrics on test set
        with otel_span('hsm_lcr.eval'):
         print("\nComputing LIR / LCC / HCS on test set...")
        inf_model = trainer.model
        metrics = compute_paper_metrics(inf_model, tokenizer, data_dir, device, n_eval=60)
        print(f"  LIR={metrics['lir']:.3f}  LCC={metrics['lcc']:.3f}  HCS={metrics['hcs']:.3f}  (n={metrics['n_eval']})")
        push_train_metrics("hsm-lcr", step=1,
            lir=metrics["lir"], lcc=metrics["lcc"], hcs=metrics["hcs"])
        mlflow.log_metrics(metrics)

        # Upload to GCS
        try:
            from google.cloud import storage as gcs_lib
            gcs_path = f"{GCS_BUCKET}/hsm-lcr/paper-{split}-adapter"
            client = gcs_lib.Client()
            bucket = client.bucket("blaze-ml-models")
            for f in adapter_dir.iterdir():
                blob = bucket.blob(f"hsm-lcr/paper-{split}-adapter/{f.name}")
                blob.upload_from_filename(str(f))
            print(f"  Adapter uploaded → {gcs_path}")
            mlflow.log_param("gcs_adapter_path", gcs_path)
        except Exception as e:
            print(f"  GCS upload skipped: {e}")

        # Register in Model Registry
        run_id = run.info.run_id
        try:
            client_mlflow = mlflow.tracking.MlflowClient()
            try:
                client_mlflow.create_registered_model("hsm-lcr-paper-lora")
            except Exception:
                pass
            mv = client_mlflow.create_model_version(name="hsm-lcr-paper-lora", source=f"s3://mlflow-artifacts/2/{run_id}/artifacts/final_adapter", run_id=run_id)
            client_mlflow.set_model_version_tag("hsm-lcr-paper-lora", mv.version, "split", split)
            client_mlflow.set_model_version_tag("hsm-lcr-paper-lora", mv.version, "lir", str(round(metrics["lir"], 3)))
            client_mlflow.set_model_version_tag("hsm-lcr-paper-lora", mv.version, "lcc", str(round(metrics["lcc"], 3)))
            client_mlflow.set_model_version_tag("hsm-lcr-paper-lora", mv.version, "hcs", str(round(metrics["hcs"], 3)))
            client_mlflow.transition_model_version_stage("hsm-lcr-paper-lora", mv.version, "Staging")
            print(f"  Registered: hsm-lcr-paper-lora v{mv.version} → Staging")
        except Exception as e:
            print(f"  Model registry skipped: {e}")

        from otel_training import flush_traces; flush_traces()
        flush_langfuse()
        print(f"\nMLflow run: {run_id}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["mini", "full"], default="mini")
    ap.add_argument("--gpu", action="store_true", default=True)
    ap.add_argument("--no-gpu", dest="gpu", action="store_false")
    args = ap.parse_args()
    train(args.split, args.gpu)

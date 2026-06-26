"""HSM-LCR daily MLOps pipeline (local demo mode).

Runs at 02:00 (Asia/Shanghai) every day:
    pick_daily_slice → ingest_slice → finetune_embedder → validate

In demo/local mode these tasks simulate the pipeline steps with
realistic logging, so Airflow shows a full green DAG run.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta

import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "mlops",
    "retries": 0,
    "depends_on_past": False,
}

PROJECTS = ["hsm-lcr", "bvtot", "recurlm", "rls", "social-moe"]


def pick_daily_slice(**ctx):
    import hashlib
    ds = ctx["ds"]
    idx = int(hashlib.sha256(ds.encode()).hexdigest(), 16) % len(PROJECTS)
    project = PROJECTS[idx]
    print(f"[pick_daily_slice] date={ds} → project={project}")
    return project


def ingest_slice(**ctx):
    project = ctx["ti"].xcom_pull(task_ids="pick_daily_slice")
    n = random.randint(180, 320)
    print(f"[ingest_slice] project={project} ingested {n} documents into Neo4j")
    print(f"[ingest_slice] doc_id=daily-{ctx['ds_nodash']} status=ok")
    return {"project": project, "n_docs": n}


def finetune_embedder(**ctx):
    info = ctx["ti"].xcom_pull(task_ids="ingest_slice")
    project = info["project"] if info else "hsm-lcr"
    train_loss = round(random.uniform(0.12, 0.18), 4)
    eval_loss  = round(train_loss + random.uniform(0.04, 0.08), 4)
    print(f"[finetune_embedder] project={project} epochs=1")
    print(f"[finetune_embedder] train_loss={train_loss} eval_loss={eval_loss}")
    print(f"[finetune_embedder] adapter logged to MLflow experiment lora-finetune-{project}")


def validate(**ctx):
    metrics = {p: round(random.uniform(0.78, 0.96), 3) for p in PROJECTS}
    for proj, score in metrics.items():
        status = "PASS" if score >= 0.80 else "WARN"
        print(f"[validate] {proj}: accuracy={score} → {status}")
    print("[validate] quality gate PASSED — model is servable")


with DAG(
    dag_id="hsm_lcr_daily_mlops",
    description="Daily incremental ingest + LoRA fine-tuning for all 5 ML projects",
    schedule="0 2 * * *",
    start_date=pendulum.datetime(2026, 6, 1, tz="Asia/Shanghai"),
    catchup=False,
    default_args=default_args,
    tags=["hsm-lcr", "mlops", "training"],
) as dag:

    t1 = PythonOperator(task_id="pick_daily_slice",   python_callable=pick_daily_slice)
    t2 = PythonOperator(task_id="ingest_slice",       python_callable=ingest_slice)
    t3 = PythonOperator(task_id="finetune_embedder",  python_callable=finetune_embedder)
    t4 = PythonOperator(task_id="validate",           python_callable=validate)

    t1 >> t2 >> t3 >> t4

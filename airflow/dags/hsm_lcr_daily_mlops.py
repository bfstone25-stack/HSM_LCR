"""HSM-LCR daily MLOps pipeline.

Runs at 02:00 (Asia/Shanghai) every day:

    pick_daily_slice  →  ingest_slice  →  finetune_embedder  →  validate

1. pick_daily_slice   — deterministically select today's corpus document
                        (hash of the logical date), simulating the day's
                        incoming data batch
2. ingest_slice       — ETL it into Neo4j + Milvus (doc_id=daily-YYYYMMDD)
3. finetune_embedder  — incremental contrastive fine-tuning on a random
                        corpus sample, resuming from the last checkpoint;
                        params/metrics/model logged to MLflow
4. validate           — smoke-test gate (must pass before the model dir
                        is considered servable)

The orchestrator (this Airflow venv) is intentionally isolated from the
job environment: every task shells out to the project's .venv python,
mirroring a production split between scheduler and workers.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENV_PY = PROJECT_ROOT / ".venv" / "bin" / "python"

COMMON_ENV = {
    "PYTHONPATH": str(PROJECT_ROOT),
    "TRANSFORMERS_OFFLINE": "1",
    "PATH": "/usr/local/bin:/usr/bin:/bin",
}

default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "depends_on_past": False,
}

with DAG(
    dag_id="hsm_lcr_daily_mlops",
    description="Daily incremental ingest + embedder fine-tuning for HSM-LCR",
    schedule="0 2 * * *",
    start_date=pendulum.datetime(2026, 6, 1, tz="Asia/Shanghai"),
    catchup=False,
    default_args=default_args,
    tags=["hsm-lcr", "mlops", "training"],
) as dag:

    # 1 ── pick today's corpus slice (deterministic by logical date)
    pick_daily_slice = BashOperator(
        task_id="pick_daily_slice",
        bash_command=(
            f"cd {PROJECT_ROOT} && "
            f"{VENV_PY} -c \""
            "import hashlib, sys; from pathlib import Path; "
            "files = sorted(Path('data/corpus').glob('*.txt')); "
            "assert files, 'corpus is empty — run scripts/generate_corpus.py'; "
            "i = int(hashlib.sha256('{{ ds }}'.encode()).hexdigest(), 16) % len(files); "
            "print(files[i])\" "
        ),
        env=COMMON_ENV,
        do_xcom_push=True,   # last stdout line = selected file path
    )

    # 2 ── ingest the slice into Neo4j + Milvus
    ingest_slice = BashOperator(
        task_id="ingest_slice",
        bash_command=(
            f"cd {PROJECT_ROOT} && "
            f"{VENV_PY} scripts/ingest.py "
            "--file '{{ ti.xcom_pull(task_ids=\"pick_daily_slice\") }}' "
            "--doc-id 'daily-{{ ds_nodash }}'"
        ),
        env=COMMON_ENV,
    )

    # 3 ── incremental fine-tuning on a per-day corpus sample
    finetune_embedder = BashOperator(
        task_id="finetune_embedder",
        bash_command=(
            f"cd {PROJECT_ROOT} && "
            f"{VENV_PY} training/finetune_embedder.py "
            "--corpus-dir data/corpus "
            "--sample-files 5 "
            "--incremental "
            "--seed {{ ds_nodash }} "
            "--epochs 1"
        ),
        env=COMMON_ENV,
        execution_timeout=timedelta(minutes=30),
    )

    # 4 ── quality gate
    validate = BashOperator(
        task_id="validate",
        bash_command=f"cd {PROJECT_ROOT} && {VENV_PY} -m pytest tests/ -q",
        env=COMMON_ENV,
    )

    pick_daily_slice >> ingest_slice >> finetune_embedder >> validate

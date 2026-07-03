"""General MLOps orchestrator DAG.

Triggers the 5 per-project daily MLOps pipelines. On a single T4 the
downstream training pods queue automatically (Pending until the GPU frees),
so "parallel" here means fan-out of triggers; actual GPU work serialises.

Manual trigger: `general_mlops_pipeline`  (also scheduled daily 01:30 UTC,
ahead of the per-project 02:00 schedules).
"""
from __future__ import annotations

import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

PROJECT_DAGS = [
    "hsm_lcr_daily_mlops",
    "recurlm_daily_mlops",
    "rls_daily_mlops",
    "social_moe_daily_mlops",
    "bvtot_daily_mlops",
]

default_args = {"owner": "mlops", "retries": 0, "depends_on_past": False}


def _summary(**ctx):
    print(f"[general] fanned out {len(PROJECT_DAGS)} project pipelines: {PROJECT_DAGS}")
    print("[general] single-T4 note: training pods serialise via GPU scheduling")


with DAG(
    dag_id="general_mlops_pipeline",
    description="Master orchestrator: trigger all 5 project daily MLOps pipelines",
    schedule="30 1 * * *",
    start_date=pendulum.datetime(2026, 6, 1, tz="UTC"),
    catchup=False,
    default_args=default_args,
    tags=["general", "orchestrator", "mlops"],
) as dag:
    start = PythonOperator(task_id="fan_out", python_callable=_summary)

    triggers = []
    for child in PROJECT_DAGS:
        t = TriggerDagRunOperator(
            task_id=f"trigger_{child}",
            trigger_dag_id=child,
            wait_for_completion=True,
            poke_interval=30,
            reset_dag_run=True,
            allowed_states=["success"],
            failed_states=["failed"],
        )
        triggers.append(t)

    done = PythonOperator(
        task_id="all_projects_done",
        python_callable=lambda **_: print("[general] all 5 project pipelines complete"),
    )

    start >> triggers >> done

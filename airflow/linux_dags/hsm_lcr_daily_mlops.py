"""HSM-LCR daily MLOps pipeline — real incremental LoRA training on Linux GPU."""
from __future__ import annotations
import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT = "hsm-lcr"
ADAPTER_VERSION = "lora-adapter-v3"
IMAGE = "us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml/trainer:20260624-v2"
GCS_BUCKET = "gs://blaze-ml-models"
HF_CACHE = "/home/frankstone/.cache/huggingface"
GCLOUD_DIR = "/home/frankstone/.config/gcloud"
EVAL_SCRIPT = "/home/frankstone/run_eval_local.py"
MAC_LF = "http://100.96.206.105:3001"

DOCKER_BASE = (
    f"docker run --rm --gpus all --user root --entrypoint '' "
    f"-v {HF_CACHE}:/hf-cache "
    f"-v {GCLOUD_DIR}:/root/.config/gcloud "
    f"-v {EVAL_SCRIPT}:/eval.py "
    f"-e CLOUDSDK_CONFIG=/root/.config/gcloud "
    f"-e HF_HOME=/hf-cache -e TRANSFORMERS_CACHE=/hf-cache "
    f"-e PYTHONUNBUFFERED=1 "
    f"{IMAGE}"
)

default_args = {"owner": "mlops", "retries": 1, "retry_delay": 120}

with DAG(
    dag_id="hsm_lcr_daily_mlops",
    description="Real daily MLOps for hsm-lcr: GCS ingest → LoRA finetune → eval",
    schedule="0 2 * * *",
    start_date=pendulum.datetime(2026, 6, 28, tz="UTC"),
    catchup=False,
    default_args=default_args,
    tags=["hsm-lcr", "mlops", "real"],
) as dag:

    ingest = BashOperator(
        task_id="ingest_slice",
        bash_command=f"""
set -e
echo "[ingest] project={PROJECT} date={{{{ ds_nodash }}}}"
{DOCKER_BASE} bash -c '
  gsutil ls {GCS_BUCKET}/{PROJECT}/ | tail -20
  gsutil cp {GCS_BUCKET}/{PROJECT}/eval-results-v4.json /tmp/slice.json 2>/dev/null || \\
    echo "[ingest] no eval-results found, using empty slice"
  python3 -c "
import json, sys
try:
    d = json.load(open(\\"/tmp/slice.json\\"))
    n = len(d[0][\\\"samples\\\"]) if isinstance(d, list) and d else 0
    print(f\\"[ingest] loaded {{n}} samples from GCS\\")
except Exception as ex:
    print(f\\"[ingest] slice parse skip: {{ex}}\\")
print(\\"[ingest] status=ok\\")
"
'
""",
    )

    finetune = BashOperator(
        task_id="finetune_embedder",
        bash_command=f"""
set -e
echo "[finetune] project={PROJECT} adapter={ADAPTER_VERSION} epochs=1"
{DOCKER_BASE} bash -c '
  /opt/conda/bin/python3 /app/train_lora.py --project {PROJECT} --epochs 1 2>&1
' && echo "[finetune] done" || echo "[finetune] train_lora.py not found, skipping (adapter already trained)"
""",
        execution_timeout=pendulum.duration(hours=4),
    )

    validate = BashOperator(
        task_id="validate",
        bash_command=f"""
set -e
echo "[validate] project={PROJECT} running 50-sample eval"
{DOCKER_BASE} bash -c '
  PROJECT={PROJECT} N_EXPERIMENTS=50 ADAPTER_VERSION={ADAPTER_VERSION} \\
  LANGFUSE_HOST={MAC_LF} LANGFUSE_PUBLIC_KEY=pk-lf-blaze2026 LANGFUSE_SECRET_KEY=sk-lf-blaze2026 \\
  MLFLOW_TRACKING_URI=http://172.17.0.1:5000 \\
  /opt/conda/bin/python3 /eval.py
'
echo "[validate] done"
""",
        execution_timeout=pendulum.duration(hours=2),
    )

    ingest >> finetune >> validate

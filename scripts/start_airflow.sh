#!/usr/bin/env bash
# scripts/start_airflow.sh — start the Airflow orchestrator (standalone mode)
#
# Airflow lives in its own venv (.venv-airflow) so orchestrator deps never
# clash with the training/serving environment (.venv).  DAG tasks shell out
# to .venv/bin/python — see airflow/dags/hsm_lcr_daily_mlops.py.
#
# First-time setup:
#   python3.12 -m venv .venv-airflow
#   .venv-airflow/bin/pip install "apache-airflow==2.10.5" \
#     --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt"
#
# Usage:
#   bash scripts/start_airflow.sh          # web UI at http://localhost:8081
#   pkill -f "airflow"                     # stop

set -euo pipefail
cd "$(dirname "$0")/.."

export AIRFLOW_HOME="$PWD/airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/airflow/dags"
export AIRFLOW__CORE__DEFAULT_TIMEZONE="Asia/Shanghai"
export AIRFLOW__CORE__LOAD_EXAMPLES="False"
export AIRFLOW__WEBSERVER__WEB_SERVER_PORT="8081"   # 8080 is Jenkins
export PATH="$PWD/.venv-airflow/bin:$PATH"

airflow db migrate 2>&1 | tail -1
exec airflow standalone

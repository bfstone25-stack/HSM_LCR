#!/usr/bin/env bash
# start-local-dashboards.sh
# Mac上启动所有MLOps dashboards并从GCS导入历史数据
# 覆盖: MLflow(via Postgres), Prometheus TSDB, Grafana DB, Neo4j, eval JSONs
#
# 使用方式: ./scripts/start-local-dashboards.sh [BACKUP_GCS_PATH]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/../docker-compose.mlops.yml"
LATEST_BACKUP_PTR="gs://blaze-ml-models/backups/LATEST"
GCS_EVAL_BASE="gs://blaze-ml-models"

if [ -n "${1:-}" ]; then
    BACKUP_PATH="$1"
else
    echo "检查最新备份..."
    BACKUP_PATH=$(gcloud storage cat "${LATEST_BACKUP_PTR}" 2>/dev/null || echo "")
fi

echo "=== Mac本地MLOps Dashboard ==="
[ -n "${BACKUP_PATH}" ] && echo "备份: ${BACKUP_PATH}" || echo "无备份 (空库)"
echo ""

# ── 1. 启动Docker服务 ─────────────────────────────────────────────────────────
echo "[1/7] 启动Docker Compose服务..."
docker compose -f "${COMPOSE_FILE}" up -d 2>&1 | grep -E "Started|Running|healthy|Error" || true

# 等待Postgres
echo "  等待Postgres..."
for i in $(seq 1 30); do
    docker exec mlops-postgres pg_isready -U admin -q 2>/dev/null && break
    sleep 2
done
echo "  ✓ Postgres就绪"

# ── 2. 导入Postgres (MLflow实验 + Airflow记录 + Langfuse traces) ──────────────
echo "[2/7] 导入Postgres数据..."
if [ -n "${BACKUP_PATH}" ]; then
    gcloud storage cp "${BACKUP_PATH}/postgres-dump.sql" /tmp/pg-restore.sql 2>/dev/null && {
        # 先断开连接再恢复
        docker exec mlops-postgres psql -U admin -d postgres -c \
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname IN ('mlflow','airflow','langfuse') AND pid <> pg_backend_pid();" 2>/dev/null || true
        docker exec -i mlops-postgres psql -U admin -d postgres < /tmp/pg-restore.sql 2>&1 | grep -E "ERROR|WARN|CREATE|DROP" | head -20 || true
        echo "  ✓ Postgres已恢复 (MLflow实验 + Langfuse traces + Airflow runs)"
    } || echo "  ⚠ 无Postgres备份"
else
    echo "  ⚠ 无备份路径，跳过"
fi

# ── 3. 导入Prometheus TSDB ────────────────────────────────────────────────────
echo "[3/7] 导入Prometheus历史数据..."
if [ -n "${BACKUP_PATH}" ]; then
    gcloud storage cp "${BACKUP_PATH}/prometheus-snapshot.tar.gz" /tmp/prom-snap.tar.gz 2>/dev/null && {
        docker cp /tmp/prom-snap.tar.gz mlops-prometheus:/tmp/
        # 解压到prometheus数据目录
        docker exec mlops-prometheus sh -c \
            "mkdir -p /prometheus && tar xzf /tmp/prom-snap.tar.gz -C /prometheus/ 2>/dev/null && echo ok" || true
        # 重启Prometheus以加载快照
        docker restart mlops-prometheus >/dev/null 2>&1
        sleep 5
        echo "  ✓ Prometheus历史metrics已恢复 (Grafana可查看eval_delta等)"
    } || echo "  ⚠ 无Prometheus备份"
else
    echo "  ⚠ 无备份路径，跳过"
fi

# ── 4. 导入Grafana DB (dashboards + datasources) ──────────────────────────────
echo "[4/7] 导入Grafana DB..."
if [ -n "${BACKUP_PATH}" ]; then
    gcloud storage cp "${BACKUP_PATH}/grafana.db" /tmp/grafana-backup.db 2>/dev/null && {
        docker cp /tmp/grafana-backup.db mlops-grafana:/var/lib/grafana/grafana.db
        docker restart mlops-grafana >/dev/null 2>&1
        sleep 5
        echo "  ✓ Grafana dashboards已恢复"
    } || echo "  ⚠ 无Grafana备份"
else
    echo "  ⚠ 无备份路径，跳过"
fi

# ── 5. 初始化/恢复Neo4j ───────────────────────────────────────────────────────
echo "[5/7] 初始化Neo4j RLS知识图谱..."
for i in $(seq 1 20); do
    docker exec mlops-neo4j cypher-shell -u neo4j -p password "RETURN 1" &>/dev/null && break
    sleep 3
done

NODE_COUNT=$(docker exec mlops-neo4j cypher-shell -u neo4j -p password \
    "MATCH (n) RETURN count(n) as c" --format plain 2>/dev/null | grep -v "^c$" | tail -1 || echo "0")
if [ "${NODE_COUNT:-0}" = "0" ]; then
    # Try restored export first
    if [ -n "${BACKUP_PATH}" ]; then
        gcloud storage cp "${BACKUP_PATH}/neo4j-export.cypher" /tmp/neo4j-export.cypher 2>/dev/null && {
            docker cp /tmp/neo4j-export.cypher mlops-neo4j:/var/lib/neo4j/import/
            docker exec mlops-neo4j cypher-shell -u neo4j -p password \
                --file /var/lib/neo4j/import/neo4j-export.cypher 2>&1 | tail -3 || true
        } || true
    fi
    # Always ensure base knowledge graph exists
    docker cp "${SCRIPT_DIR}/neo4j-init-rls.cypher" mlops-neo4j:/var/lib/neo4j/import/
    docker exec mlops-neo4j cypher-shell -u neo4j -p password \
        --file /var/lib/neo4j/import/neo4j-init-rls.cypher 2>&1 | tail -3
    echo "  ✓ Neo4j RLS知识图谱已加载"
else
    echo "  ✓ Neo4j已有数据 (${NODE_COUNT} 节点)"
fi

# ── 6. 从GCS下载eval JSONs并导入MLflow ───────────────────────────────────────
echo "[6/7] 下载最新eval结果并导入MLflow..."
mkdir -p /tmp/eval-results-v4
LOADED=0
for proj in hsm-lcr recurlm rls social-moe bvtot; do
    SRC="${GCS_EVAL_BASE}/${proj}/eval-results-v4.json"
    DEST="/tmp/eval-results-v4/${proj}-eval-v4.json"
    gcloud storage cp "${SRC}" "${DEST}" 2>/dev/null && LOADED=$((LOADED+1)) || true
done

if [ "${LOADED}" -gt "0" ]; then
    # Copy to MLflow container and load
    for proj in hsm-lcr recurlm rls social-moe bvtot; do
        FILE="/tmp/eval-results-v4/${proj}-eval-v4.json"
        [ -f "${FILE}" ] && docker cp "${FILE}" mlops-mlflow:/tmp/ || true
    done
    docker exec mlops-mlflow sh -c "GIT_PYTHON_REFRESH=quiet python3 - << 'PYEOF'
import json, os, sys
os.environ['GIT_PYTHON_REFRESH'] = 'quiet'
import mlflow
mlflow.set_tracking_uri('http://localhost:5000')
projects = ['hsm-lcr','recurlm','rls','social-moe','bvtot']
for proj in projects:
    p = f'/tmp/{proj}-eval-v4.json'
    if not os.path.exists(p):
        continue
    with open(p) as f:
        d = json.load(f)
    mlflow.set_experiment(proj)
    with mlflow.start_run(run_name='lora-adapter-v3-50eval'):
        mlflow.log_param('adapter', d.get('adapter','lora-adapter-v3'))
        mlflow.log_param('n_samples', d.get('n', 50))
        mlflow.log_metric('mean_base_ppl', d.get('mean_base_ppl', 0))
        mlflow.log_metric('mean_lora_ppl', d.get('mean_lora_ppl', 0))
        mlflow.log_metric('mean_delta', d.get('mean_delta', 0))
        for i, r in enumerate(d.get('samples', [])):
            mlflow.log_metric('delta', r.get('delta',0), step=i)
            mlflow.log_metric('latency_ms', r.get('latency_ms',0), step=i)
    print(f'OK {proj} delta={d.get(\"mean_delta\",0):.4f}', flush=True)
PYEOF
" 2>&1 | grep -E "OK|ERROR|Experiment"
    echo "  ✓ MLflow实验数据已加载 (${LOADED}/5 项目)"
else
    echo "  ⚠ 未找到v4 eval结果 (先运行 run-full-session.sh)"
fi

# ── 7. 打开浏览器 ─────────────────────────────────────────────────────────────
echo "[7/7] 等待服务就绪并打开dashboards..."
sleep 5

echo ""
echo "=== Dashboard URLs ==="
echo "  MLflow    http://localhost:5001  (训练实验 + eval metrics)"
echo "  Grafana   http://localhost:3000  (admin/admin — eval_delta charts)"
echo "  Prometheus http://localhost:9090  (raw metrics)"
echo "  Jaeger    http://localhost:16686  (eval inference traces)"
echo "  Airflow   http://localhost:8080  (admin/admin123)"
echo "  Jenkins   http://localhost:8090"
echo "  Neo4j     http://localhost:7474  (neo4j/password — RLS图谱)"
echo "  MinIO     http://localhost:9001  (minioadmin/minioadmin)"
echo "  Portainer http://localhost:9002"
echo "  Langfuse  http://localhost:3001  (LLM call traces)"
echo ""

open http://localhost:5001 &
open http://localhost:3000 &
open http://localhost:16686 &
open http://localhost:7474 &
open http://localhost:3001 &

echo "停止: docker compose -f docker-compose.mlops.yml down"

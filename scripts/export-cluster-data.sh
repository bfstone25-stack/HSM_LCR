#!/usr/bin/env bash
# export-cluster-data.sh
# 在关闭GKE cluster之前运行——把所有dashboard数据导出到GCS
# 确保下次在Mac本地可以恢复所有metrics和历史数据
#
# 使用方式: ./scripts/export-cluster-data.sh
# 前提: kubectl已配置好blaze-k8s集群

set -euo pipefail

GCS_BACKUP="gs://blaze-ml-models/backups/$(date +%Y%m%d-%H%M)"
NAMESPACE_INFRA="infra"

echo "=== MLOps Data Export → ${GCS_BACKUP} ==="
echo ""

# ── 1. Postgres dump (MLflow + Airflow + Langfuse schema) ────────────────────
echo "[1/5] Exporting Postgres databases..."
kubectl exec -n ${NAMESPACE_INFRA} deploy/postgres -- \
    pg_dumpall -U admin --clean --if-exists \
    > /tmp/postgres-dump.sql
gcloud storage cp /tmp/postgres-dump.sql "${GCS_BACKUP}/postgres-dump.sql"
echo "  ✓ Postgres → ${GCS_BACKUP}/postgres-dump.sql"

# ── 2. Prometheus TSDB snapshot ───────────────────────────────────────────────
echo "[2/5] Creating Prometheus TSDB snapshot..."
SNAP_RESULT=$(kubectl exec -n ${NAMESPACE_INFRA} deploy/prometheus -- \
    wget -qO- --post-data='' 'http://localhost:9090/api/v1/admin/tsdb/snapshot')
SNAP_NAME=$(echo "${SNAP_RESULT}" | python3 -c "import sys,json; print(json.load(sys.stdin)['data']['name'])")
kubectl exec -n ${NAMESPACE_INFRA} deploy/prometheus -- tar czf /tmp/prom-snapshot.tar.gz \
    -C /prometheus/snapshots "${SNAP_NAME}"
kubectl cp ${NAMESPACE_INFRA}/$(kubectl get pod -n ${NAMESPACE_INFRA} -l app=prometheus -o name | head -1 | cut -d/ -f2):/tmp/prom-snapshot.tar.gz \
    /tmp/prom-snapshot.tar.gz
gcloud storage cp /tmp/prom-snapshot.tar.gz "${GCS_BACKUP}/prometheus-snapshot.tar.gz"
echo "  ✓ Prometheus → ${GCS_BACKUP}/prometheus-snapshot.tar.gz"

# ── 3. Neo4j dump ─────────────────────────────────────────────────────────────
echo "[3/5] Exporting Neo4j graph..."
kubectl exec -n ${NAMESPACE_INFRA} deploy/neo4j -- \
    neo4j-admin database dump neo4j --to-stdout 2>/dev/null \
    > /tmp/neo4j-dump.cypher.gz || \
kubectl exec -n ${NAMESPACE_INFRA} deploy/neo4j -- \
    neo4j-admin dump --database=neo4j --to=/tmp/neo4j.dump && \
kubectl cp ${NAMESPACE_INFRA}/$(kubectl get pod -n ${NAMESPACE_INFRA} -l app=neo4j -o name | head -1 | cut -d/ -f2):/tmp/neo4j.dump \
    /tmp/neo4j-dump.dump
gcloud storage cp /tmp/neo4j-dump.dump "${GCS_BACKUP}/neo4j-dump.dump" 2>/dev/null || \
gcloud storage cp /tmp/neo4j-dump.cypher.gz "${GCS_BACKUP}/neo4j-dump.cypher.gz"
echo "  ✓ Neo4j → ${GCS_BACKUP}/neo4j-dump.*"

# ── 4. Grafana SQLite DB ──────────────────────────────────────────────────────
echo "[4/5] Exporting Grafana database (dashboards, datasources)..."
GRAFANA_POD=$(kubectl get pod -n ${NAMESPACE_INFRA} -l app=grafana -o name | head -1 | cut -d/ -f2)
kubectl cp ${NAMESPACE_INFRA}/${GRAFANA_POD}:/var/lib/grafana/grafana.db /tmp/grafana.db 2>/dev/null || \
kubectl exec -n ${NAMESPACE_INFRA} deploy/grafana -- find /var/lib/grafana -name "*.db" -exec cat {} \; > /tmp/grafana.db || true
if [ -s /tmp/grafana.db ]; then
    gcloud storage cp /tmp/grafana.db "${GCS_BACKUP}/grafana.db"
    echo "  ✓ Grafana → ${GCS_BACKUP}/grafana.db"
else
    echo "  ⚠ Grafana DB empty or not accessible (Grafana using PVC without data?)"
fi

# ── 5. MLflow artifacts on GCS ────────────────────────────────────────────────
echo "[5/5] MLflow artifacts already in GCS (gs://blaze-ml-models/), skipping..."
echo "  ✓ Adapters: gs://blaze-ml-models/*/lora-adapter-v3/"
echo "  ✓ Eval results: gs://blaze-ml-models/*/eval-results-v3.json"

echo ""
echo "=== Export Complete ==="
echo "Backup location: ${GCS_BACKUP}"
echo ""
echo "To restore on Mac:"
echo "  export BACKUP_PATH=${GCS_BACKUP}"
echo "  ./scripts/start-local-dashboards.sh"
echo ""
echo "Latest backup pointer:"
echo "${GCS_BACKUP}" | gcloud storage cp - gs://blaze-ml-models/backups/LATEST
echo ""
echo "Next: safe to scale down cluster"
echo "  kubectl scale deployment --all -n infra --replicas=0"
echo "  kubectl scale deployment --all -n ml --replicas=0"
echo "  gcloud container clusters resize blaze-k8s --node-pool=t4-gpu-spot --num-nodes=0 --zone=us-central1-a --quiet"
echo "  gcloud container clusters resize blaze-k8s --node-pool=system-spot-pool --num-nodes=0 --zone=us-central1-a --quiet"

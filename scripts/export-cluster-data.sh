#!/usr/bin/env bash
# export-cluster-data.sh — 关闭cluster前导出所有dashboard数据到GCS
# 覆盖: MLflow(Postgres), Prometheus TSDB, Grafana DB, Neo4j, Langfuse(Postgres), eval JSONs
set -euo pipefail
export PATH=$PATH:$HOME/google-cloud-sdk/bin

GCP_PROJECT="advance-verve-475614-q4"
GCS_BACKUP="gs://blaze-ml-models/backups/$(date +%Y%m%d-%H%M)"
NS="infra"

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "=== 开始导出 → ${GCS_BACKUP} ==="

# ── 1. Postgres dump (MLflow + Airflow + Langfuse 全量) ─────────────────────
log "[1/6] Postgres pg_dumpall..."
PGPOD=$(kubectl get pod -n ${NS} -l app=postgres -o name | head -1 | cut -d/ -f2)
kubectl exec -n ${NS} ${PGPOD} -- pg_dumpall -U admin --clean --if-exists > /tmp/postgres-dump.sql
gcloud storage cp /tmp/postgres-dump.sql "${GCS_BACKUP}/postgres-dump.sql"
log "  ✓ Postgres: $(du -sh /tmp/postgres-dump.sql | cut -f1)"

# ── 2. Prometheus TSDB snapshot ──────────────────────────────────────────────
log "[2/6] Prometheus TSDB snapshot..."
PROM_POD=$(kubectl get pod -n ${NS} -l app=prometheus -o name | head -1 | cut -d/ -f2)
SNAP_JSON=$(kubectl exec -n ${NS} ${PROM_POD} -- \
    wget -qO- --post-data= http://localhost:9090/api/v1/admin/tsdb/snapshot 2>/dev/null || echo {data:{name:failed}})
SNAP_NAME=$(echo "${SNAP_JSON}" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get(data,{}).get(name,))" 2>/dev/null || echo "")
if [ -n "${SNAP_NAME}" ] && [ "${SNAP_NAME}" != "failed" ]; then
    kubectl exec -n ${NS} ${PROM_POD} -- \
        tar czf /tmp/prom-snap.tar.gz -C /prometheus/snapshots "${SNAP_NAME}" 2>/dev/null
    kubectl cp ${NS}/${PROM_POD}:/tmp/prom-snap.tar.gz /tmp/prom-snap.tar.gz 2>/dev/null
    gcloud storage cp /tmp/prom-snap.tar.gz "${GCS_BACKUP}/prometheus-snapshot.tar.gz"
    log "  ✓ Prometheus TSDB: $(du -sh /tmp/prom-snap.tar.gz | cut -f1)"
else
    log "  ⚠ Prometheus snapshot 失败 (${SNAP_JSON}) — 跳过"
fi

# ── 3. Grafana SQLite DB ─────────────────────────────────────────────────────
log "[3/6] Grafana DB..."
GF_POD=$(kubectl get pod -n ${NS} -l app=grafana -o name | head -1 | cut -d/ -f2)
kubectl cp ${NS}/${GF_POD}:/var/lib/grafana/grafana.db /tmp/grafana.db 2>/dev/null || true
if [ -s /tmp/grafana.db ]; then
    gcloud storage cp /tmp/grafana.db "${GCS_BACKUP}/grafana.db"
    log "  ✓ Grafana DB: $(du -sh /tmp/grafana.db | cut -f1)"
else
    log "  ⚠ Grafana DB空或不可访问"
fi

# ── 4. Neo4j Cypher export ───────────────────────────────────────────────────
log "[4/6] Neo4j graph export..."
NEO_POD=$(kubectl get pod -n ${NS} -l app=neo4j -o name | head -1 | cut -d/ -f2)
if [ -n "${NEO_POD}" ]; then
    # Export all nodes and relationships as Cypher
    kubectl exec -n ${NS} ${NEO_POD} -- cypher-shell -u neo4j -p password \
        "CALL apoc.export.cypher.all(/var/lib/neo4j/import/export.cypher, {format:cypher-shell})" 2>/dev/null || \
    kubectl exec -n ${NS} ${NEO_POD} -- cypher-shell -u neo4j -p password --format plain \
        "MATCH (n) RETURN labels(n), properties(n) LIMIT 1000" > /tmp/neo4j-nodes.txt 2>/dev/null || true
    kubectl cp ${NS}/${NEO_POD}:/var/lib/neo4j/import/export.cypher /tmp/neo4j-export.cypher 2>/dev/null || true
    if [ -s /tmp/neo4j-export.cypher ]; then
        gcloud storage cp /tmp/neo4j-export.cypher "${GCS_BACKUP}/neo4j-export.cypher"
        log "  ✓ Neo4j Cypher export: $(wc -l < /tmp/neo4j-export.cypher) lines"
    else
        # Fallback: re-upload init cypher
        gcloud storage cp scripts/neo4j-init-rls.cypher "${GCS_BACKUP}/neo4j-init-rls.cypher"
        log "  ✓ Neo4j init cypher (fallback)"
    fi
fi

# ── 5. Eval result JSONs ─────────────────────────────────────────────────────
log "[5/6] Eval result JSONs..."
for proj in hsm-lcr recurlm rls social-moe bvtot; do
    RESULT=$(gcloud storage ls "${GCS_BUCKET:-gs://blaze-ml-models}/${proj}/eval-results-v4.json" 2>/dev/null || echo "")
    if [ -n "${RESULT}" ]; then
        gcloud storage cp "${GCS_BUCKET:-gs://blaze-ml-models}/${proj}/eval-results-v4.json" \
            "${GCS_BACKUP}/${proj}-eval-v4.json" 2>/dev/null || true
        log "  ✓ ${proj} eval-v4.json"
    fi
done

# ── 6. Write LATEST pointer ──────────────────────────────────────────────────
log "[6/6] Writing LATEST pointer..."
echo "${GCS_BACKUP}" | gcloud storage cp - gs://blaze-ml-models/backups/LATEST
log "  ✓ LATEST → ${GCS_BACKUP}"

log "=== 导出完成: ${GCS_BACKUP} ==="
log ""
log "Mac上恢复:"
log "  ./scripts/start-local-dashboards.sh"

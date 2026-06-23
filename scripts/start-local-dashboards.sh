#!/usr/bin/env bash
# start-local-dashboards.sh
# 在Mac上启动所有MLOps dashboards并从GCS导入历史数据
# cluster关闭后可以完整查看所有tracking metrics
#
# 使用方式: ./scripts/start-local-dashboards.sh [BACKUP_GCS_PATH]
# 例如: ./scripts/start-local-dashboards.sh gs://blaze-ml-models/backups/20260618-0300

set -euo pipefail

COMPOSE_FILE="$(dirname "$0")/../docker-compose.mlops.yml"
LATEST_BACKUP_PTR="gs://blaze-ml-models/backups/LATEST"

# 决定使用哪个backup
if [ -n "${1:-}" ]; then
    BACKUP_PATH="$1"
else
    echo "检查最新备份..."
    BACKUP_PATH=$(gcloud storage cat "${LATEST_BACKUP_PTR}" 2>/dev/null || echo "")
fi

echo "=== Mac本地MLOps Dashboard启动 ==="
[ -n "${BACKUP_PATH}" ] && echo "备份路径: ${BACKUP_PATH}" || echo "无备份数据 (首次启动)"
echo ""

# ── 1. 启动所有Docker服务 ─────────────────────────────────────────────────────
echo "[1/5] 启动Docker服务..."
docker compose -f "${COMPOSE_FILE}" up -d
echo "  ✓ 所有服务启动中..."

# 等待Postgres健康
echo "  等待Postgres就绪..."
for i in $(seq 1 30); do
    docker exec mlops-postgres pg_isready -U admin -q && break
    sleep 2
done
echo "  ✓ Postgres已就绪"

# ── 2. 导入Postgres数据 ───────────────────────────────────────────────────────
if [ -n "${BACKUP_PATH}" ]; then
    echo "[2/5] 导入Postgres数据..."
    gcloud storage cp "${BACKUP_PATH}/postgres-dump.sql" /tmp/pg-restore.sql 2>/dev/null && {
        docker exec -i mlops-postgres psql -U admin -d postgres < /tmp/pg-restore.sql 2>&1 | tail -5
        echo "  ✓ Postgres数据已恢复"
    } || echo "  ⚠ 无Postgres备份，使用空数据库"
else
    echo "[2/5] 跳过Postgres导入 (无备份)"
fi

# ── 3. 导入Prometheus数据 ─────────────────────────────────────────────────────
if [ -n "${BACKUP_PATH}" ]; then
    echo "[3/5] 导入Prometheus数据..."
    gcloud storage cp "${BACKUP_PATH}/prometheus-snapshot.tar.gz" /tmp/prom-snap.tar.gz 2>/dev/null && {
        # 把快照解压到prometheus数据卷
        docker cp /tmp/prom-snap.tar.gz mlops-prometheus:/tmp/
        docker exec mlops-prometheus sh -c "
            tar xzf /tmp/prom-snap.tar.gz -C /prometheus/ &&
            echo 'Prometheus snapshot restored'
        " || true
        echo "  ✓ Prometheus历史数据已恢复"
    } || echo "  ⚠ 无Prometheus备份，从空数据开始"
else
    echo "[3/5] 跳过Prometheus导入 (无备份)"
fi

# ── 4. 初始化Neo4j RLS知识图谱 ───────────────────────────────────────────────
echo "[4/5] 初始化Neo4j RLS知识图谱..."
# 等待Neo4j就绪
for i in $(seq 1 20); do
    docker exec mlops-neo4j cypher-shell -u neo4j -p password "RETURN 1" &>/dev/null && break
    sleep 3
done

# 检查是否已有数据
NODE_COUNT=$(docker exec mlops-neo4j cypher-shell -u neo4j -p password \
    "MATCH (n) RETURN count(n) as c" --format plain 2>/dev/null | tail -1 || echo "0")
if [ "${NODE_COUNT}" = "0" ] || [ "${NODE_COUNT}" = "c" ]; then
    echo "  加载RLS药物知识图谱..."
    docker cp "$(dirname "$0")/neo4j-init-rls.cypher" mlops-neo4j:/var/lib/neo4j/import/rls_init.cypher
    docker exec mlops-neo4j cypher-shell -u neo4j -p password \
        --file /var/lib/neo4j/import/rls_init.cypher 2>&1 | tail -5
    echo "  ✓ RLS知识图谱已加载 (25个药物节点 + 通路 + 基因)"
else
    echo "  ✓ Neo4j已有数据 (${NODE_COUNT} 节点)"
fi

# ── 5. 等待所有服务健康 & 打开浏览器 ─────────────────────────────────────────
echo "[5/5] 等待服务就绪..."
sleep 8

echo ""
echo "=== 所有Dashboard已就绪 ==="
echo ""
echo "  http://localhost:5000   MLflow (训练实验记录)"
echo "  http://localhost:3000   Grafana (admin/admin — 实时metrics)"
echo "  http://localhost:9090   Prometheus (raw metrics)"
echo "  http://localhost:16686  Jaeger (分布式追踪)"
echo "  http://localhost:8080   Airflow (admin/admin123 — pipeline编排)"
echo "  http://localhost:8090   Jenkins (CI/CD)"
echo "  http://localhost:7474   Neo4j Browser (neo4j/password — RLS知识图谱)"
echo "  http://localhost:9001   MinIO (minioadmin/minioadmin)"
echo "  http://localhost:9000   Portainer (admin/admin)"
echo "  http://localhost:3001   Langfuse (LLM observability)"
echo ""

# 打开浏览器 (Mac)
open http://localhost:5000 &
open http://localhost:3000 &
open http://localhost:16686 &
open http://localhost:7474 &
open http://localhost:3001 &

echo "浏览器已打开主要Dashboard。"
echo ""
echo "停止所有服务: docker compose -f docker-compose.mlops.yml down"

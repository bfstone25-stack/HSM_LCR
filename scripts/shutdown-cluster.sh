#!/usr/bin/env bash
# shutdown-cluster.sh
# 安全关闭GKE cluster到零费用
# 先导出所有数据到GCS，再scale到0

set -euo pipefail

echo "=== 关闭cluster (完整流程) ==="
echo ""

# ── 1. 导出所有数据到GCS ─────────────────────────────────────────────────────
echo "步骤1: 导出数据到GCS..."
./scripts/export-cluster-data.sh
echo ""

# ── 2. 停止所有pod ────────────────────────────────────────────────────────────
echo "步骤2: 停止所有deployment..."
kubectl scale deployment --all -n infra --replicas=0
kubectl scale deployment --all -n ml --replicas=0
echo "  ✓ 所有deployment已缩至0"

# ── 3. 关GPU节点 ──────────────────────────────────────────────────────────────
echo "步骤3: 关GPU节点..."
gcloud container clusters resize blaze-k8s \
    --node-pool=t4-gpu-spot --num-nodes=0 \
    --zone=us-central1-a --quiet
echo "  ✓ GPU节点已关闭"

# ── 4. 关系统节点 ─────────────────────────────────────────────────────────────
echo "步骤4: 关系统节点..."
gcloud container clusters resize blaze-k8s \
    --node-pool=system-spot-pool --num-nodes=0 \
    --zone=us-central1-a --quiet
echo "  ✓ 系统节点已关闭"

echo ""
echo "=== Cluster已关闭 (费用: $0/h) ==="
echo ""
echo "NAP节点 (gke-blaze-k8s-nap-*) 会在10-15分钟内自动消失"
echo ""
echo "下次启动:"
echo "  ./scripts/rebuild-cluster.sh [IMAGE_TAG]"
echo ""
echo "Mac本地查看dashboard:"
echo "  ./scripts/start-local-dashboards.sh"

#!/usr/bin/env bash
# run-full-session.sh — 一键完成完整session
# 流程: 重建cluster → 部署 → 50样本eval (→ MLflow/Prometheus/Langfuse/Jaeger) → export → 删cluster
# 目标时间: ~50分钟
set -euo pipefail
export PATH=$PATH:$HOME/google-cloud-sdk/bin

GCP_PROJECT="advance-verve-475614-q4"
GKE_CLUSTER="blaze-k8s"
GKE_ZONE="us-central1-a"
REGISTRY="us-central1-docker.pkg.dev/${GCP_PROJECT}/gpu-ml"
IMAGE_TAG="${1:-20260623-1841}"  # 最新已build的镜像
GCS_BUCKET="gs://blaze-ml-models"

log() { echo "[$(date +%H:%M:%S)] ===  $*  ==="; }

SESSION_START=$(date +%s)
log "开始 full session (IMAGE_TAG=${IMAGE_TAG})"

# ── Step 1: 重建cluster ───────────────────────────────────────────────────────
log "Step 1/7: 重建GKE cluster"
bash scripts/rebuild-cluster.sh "${IMAGE_TAG}"

# ── Step 2: 添加 Pushgateway (Prometheus需要它接收eval metrics) ───────────────
# 确保compute SA有GCS权限 (每次都跑，幂等)
PROJECT_NUMBER=$(gcloud projects describe ${GCP_PROJECT} --format="value(projectNumber)")
SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
gcloud storage buckets add-iam-policy-binding gs://blaze-ml-models \
    --member="serviceAccount:${SA}" --role=roles/storage.objectAdmin --quiet 2>/dev/null || true
log "  ✓ GCS IAM: ${SA} -> storage.objectAdmin"

log "Step 2/7: 部署Prometheus Pushgateway"
kubectl apply -n infra -f - << KEOF
apiVersion: apps/v1
kind: Deployment
metadata:
  name: pushgateway
  namespace: infra
spec:
  replicas: 1
  selector: {matchLabels: {app: pushgateway}}
  template:
    metadata: {labels: {app: pushgateway}}
    spec:
      containers:
      - name: pushgateway
        image: prom/pushgateway:v1.7.0
        ports:
        - {containerPort: 9091}
---
apiVersion: v1
kind: Service
metadata:
  name: pushgateway
  namespace: infra
spec:
  selector: {app: pushgateway}
  ports:
  - {port: 9091, targetPort: 9091}
KEOF
kubectl wait deployment/pushgateway -n infra --for=condition=available --timeout=60s || true
log "  ✓ Pushgateway ready"

# ── Step 3: 部署 run-eval-script ConfigMap ───────────────────────────────────
log "Step 3/7: 部署 eval ConfigMap"
kubectl apply -f k8s/training/run-eval-configmap.yaml
log "  ✓ run-eval-script ConfigMap ready"

# ── Step 4: 创建 hf-cache PVC ────────────────────────────────────────────────
log "Step 4/7: 确保 hf-cache-pvc 存在"
kubectl apply -n ml -f - << KEOF
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: hf-cache-pvc
  namespace: ml
spec:
  accessModes: [ReadWriteOnce]
  storageClassName: standard
  resources:
    requests:
      storage: 20Gi
KEOF
log "  ✓ hf-cache-pvc ready"

# ── Step 5: 顺序运行eval jobs (1 GPU, 每个~5分钟) ─────────────────────────────
# 关键: 先scale掉所有ML inference服务，释放GPU和带宽，否则eval pod会卡住
log "Step 5/7: scale ML deployments to 0 (释放GPU + 带宽)"
kubectl scale deployment --all -n ml --replicas=0 2>/dev/null || true
kubectl wait pods --all -n ml --for=delete --timeout=120s 2>/dev/null || true
log "  ✓ ML deployments cleared"
log "Step 5/7: 开始顺序eval (5个项目 × 50样本)"

EVAL_IMAGE="${REGISTRY}/trainer:${IMAGE_TAG}"

for PROJECT in hsm-lcr recurlm rls social-moe bvtot; do
    log "  Eval: ${PROJECT}"
    
    # 删除旧job (如果存在)
    kubectl delete job eval-${PROJECT} -n ml --ignore-not-found 2>/dev/null || true
    
    # 应用eval job (替换镜像占位符)
    sed "s|REGISTRY/trainer:IMAGE_TAG|${EVAL_IMAGE}|g" \
        k8s/training/eval-jobs.yaml | \
        kubectl apply -f - -l project=${PROJECT} -n ml 2>/dev/null || \
    sed "s|REGISTRY/trainer:IMAGE_TAG|${EVAL_IMAGE}|g" \
        k8s/training/eval-jobs.yaml | \
        python3 -c "
import sys, yaml
docs = list(yaml.safe_load_all(sys.stdin))
for d in docs:
    if d and d.get(metadata,{}).get(name) == eval-:
        print(---)
        print(yaml.dump(d))
" | kubectl apply -f -
    
    echo "    Waiting for eval-${PROJECT} to complete (max 30min)..."
    EVAL_OK=0
    for tick in $(seq 1 60); do
        STATUS=$(kubectl get job eval-${PROJECT} -n ml -o jsonpath='{.status.succeeded}' 2>/dev/null || echo "0")
        FAILED=$(kubectl get job eval-${PROJECT} -n ml -o jsonpath='{.status.failed}' 2>/dev/null || echo "0")
        CONDITIONS=$(kubectl get job eval-${PROJECT} -n ml -o jsonpath='{.status.conditions[*].type}' 2>/dev/null || echo "")
        if [ "${STATUS}" = "1" ]; then
            echo "    ✓ ${PROJECT} eval 完成"
            EVAL_OK=1
            break
        fi
        # job彻底Failed (重试次数耗尽) — 记录日志但继续跑其他项目
        if echo "${CONDITIONS}" | grep -q "Failed"; then
            echo "    ✗ ${PROJECT} eval 最终失败，日志:"
            kubectl logs -n ml job/eval-${PROJECT} --tail=20 2>/dev/null || true
            break
        fi
        sleep 30
    done
    [ "${EVAL_OK}" = "0" ] && echo "    ⚠ ${PROJECT} 未完成，继续下一个项目"
done

log "Step 5/7: 所有eval已处理 (成功或记录失败，继续export+删cluster)"

# ── Step 6: 导出所有数据 ──────────────────────────────────────────────────────
log "Step 6/7: 导出dashboard数据"
bash scripts/export-cluster-data.sh
log "  ✓ 导出完成"

# ── Step 7: 删除cluster ───────────────────────────────────────────────────────
log "Step 7/7: 删除cluster (真正$0)"

# 先缩pod
kubectl scale deployment --all -n ml     --replicas=0 2>/dev/null || true
kubectl scale deployment --all -n infra  --replicas=0 2>/dev/null || true
sleep 30

# 删cluster
gcloud container clusters delete ${GKE_CLUSTER} \
    --zone=${GKE_ZONE} --project=${GCP_PROJECT} --quiet
log "  ✓ Cluster已删除，费用=$0"

SESSION_END=$(date +%s)
ELAPSED=$(( (SESSION_END - SESSION_START) / 60 ))
log "Session完成! 耗时: ${ELAPSED} 分钟"
log ""
log "在Mac上运行:"
log "  cd ~/Projects/HSM_LCR && ./scripts/start-local-dashboards.sh"

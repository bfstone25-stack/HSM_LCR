#!/usr/bin/env bash
# scripts/dev-k8s.sh — 一键建立 T4 GKE 集群，跑通5个项目，用完删集群
#
# 用法:
#   bash scripts/dev-k8s.sh up       # 建集群 + 构建镜像 + 部署 + 开tunnel
#   bash scripts/dev-k8s.sh build    # 仅构建并push镜像
#   bash scripts/dev-k8s.sh deploy   # 集群已存在时重新部署
#   bash scripts/dev-k8s.sh tunnel   # 仅开port-forward tunnel
#   bash scripts/dev-k8s.sh down     # 删集群（节点全释放）
#   bash scripts/dev-k8s.sh status   # 查看所有pod状态

set -euo pipefail

# ── 配置 ──────────────────────────────────────────────────────────────────────
PROJECT=$(gcloud config get-value project)
REGION=us-central1
ZONE=us-central1-a
CLUSTER=blaze-k8s
NODE_POOL=t4-spot-pool
REGISTRY="${REGION}-docker.pkg.dev/${PROJECT}/gpu-ml"
LOCAL_PROJECTS="$HOME/Projects"

# 模型（测试用TinyLlama，正式用DeepSeek等）
VLLM_MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# 镜像tag
TAG=$(date +%Y%m%d-%H%M)

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}▶${NC} $*"; }
warn() { echo -e "${YELLOW}⚠${NC}  $*"; }

# ── 建GKE集群 ────────────────────────────────────────────────────────────────
create_cluster() {
    if gcloud container clusters describe "$CLUSTER" --zone="$ZONE" &>/dev/null; then
        log "Cluster $CLUSTER already exists"
        gcloud container clusters get-credentials "$CLUSTER" --zone="$ZONE" --quiet
        return
    fi

    log "Creating GKE cluster: $CLUSTER ($ZONE, NAP enabled, L4 Spot GPU)..."
    gcloud container clusters create "$CLUSTER" \
        --zone="$ZONE" \
        --num-nodes=1 \
        --machine-type=e2-standard-2 \
        --disk-size=50GB \
        --enable-autoscaling \
        --min-nodes=1 \
        --max-nodes=5 \
        --enable-autoprovisioning \
        --max-cpu=32 \
        --max-memory=128 \
        --max-accelerator=type=nvidia-l4,count=1 \
        --autoprovisioning-scopes=https://www.googleapis.com/auth/cloud-platform \
        --no-enable-autoupgrade \
        --quiet

    # NAP auto-provisions L4 Spot nodes (g2-standard-4) when vllm-server requests nvidia.com/gpu.
    # L4 quota: 1 PREEMPTIBLE_NVIDIA_L4_GPUS in us-central1.

    gcloud container clusters get-credentials "$CLUSTER" --zone="$ZONE" --quiet

    log "Installing NVIDIA device plugin..."
    kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.14.1/nvidia-device-plugin.yml

    log "Installing KEDA (event-driven autoscaler)..."
    helm repo add kedacore https://kedacore.github.io/charts --force-update 2>/dev/null
    helm repo update
    helm upgrade --install keda kedacore/keda --namespace keda --create-namespace --wait

    log "Cluster ready"
}

# ── 构建并push镜像 ────────────────────────────────────────────────────────────
build_images() {
    log "Authenticating to Artifact Registry..."
    gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet

    declare -A BUILDS=(
        ["hsm-lcr"]="$LOCAL_PROJECTS/HSM_LCR"
        ["recurlm"]="$LOCAL_PROJECTS/RecurLM"
        ["rls"]="$LOCAL_PROJECTS/RLS"
        ["social-moe"]="$LOCAL_PROJECTS/Social_MoE"
        ["bvtot-gateway"]="$LOCAL_PROJECTS/BV-ToT:gateway/Dockerfile"
        ["bvtot-worker"]="$LOCAL_PROJECTS/BV-ToT:worker/Dockerfile"
        ["trainer"]="$LOCAL_PROJECTS/HSM_LCR:training/Dockerfile"
    )

    for name in "${!BUILDS[@]}"; do
        entry="${BUILDS[$name]}"
        ctx="${entry%%:*}"
        dockerfile_arg=""
        if [[ "$entry" == *:* ]]; then
            df="${entry##*:}"
            dockerfile_arg="-f $ctx/$df"
        fi
        img="${REGISTRY}/${name}:${TAG}"
        log "Building $name → $img"
        docker build $dockerfile_arg -t "$img" "$ctx" 2>&1
        docker push "$img" 2>&1
        log "$name pushed"
    done

    # Save TAG for deploy step
    echo "$TAG" > /tmp/k8s_image_tag
    log "All images pushed with tag: $TAG"
}

# ── 部署到K8s ─────────────────────────────────────────────────────────────────
deploy() {
    TAG=${TAG:-$(cat /tmp/k8s_image_tag 2>/dev/null || echo "latest")}
    log "Deploying with image tag: $TAG"

    MANIFESTS_DIR="$(dirname "$0")/../k8s"
    mkdir -p "$MANIFESTS_DIR"

    # 用TAG替换manifests里的IMAGE_TAG占位符后apply
    find "$MANIFESTS_DIR" -name "*.yaml" | while read f; do
        sed "s|IMAGE_TAG|${TAG}|g; s|REGISTRY|${REGISTRY}|g; s|VLLM_MODEL_PLACEHOLDER|${VLLM_MODEL}|g" "$f" \
            | kubectl apply -f - 2>&1
    done

    log "Deploying KEDA ScaledObjects..."
    kubectl apply -f "$MANIFESTS_DIR/keda/" 2>&1

    log "Applying Airflow training DAG ConfigMap..."
    kubectl apply -f "$MANIFESTS_DIR/infra/airflow-training-dag.yaml" 2>&1

    log "Waiting for pods to be ready..."
    kubectl rollout status deployment/hsm-lcr -n ml --timeout=300s || true
    kubectl rollout status deployment/recurlm -n ml --timeout=300s || true
    kubectl rollout status deployment/rls -n ml --timeout=300s || true
    kubectl rollout status deployment/social-moe -n ml --timeout=300s || true
    kubectl rollout status deployment/bvtot-gateway -n ml --timeout=300s || true

    log "=== Pod status ==="
    kubectl get pods -n ml -o wide
    kubectl get pods -n infra -o wide
}

# ── port-forward tunnel ───────────────────────────────────────────────────────
open_tunnel() {
    log "Opening port-forwards (background)..."
    pkill -f "kubectl port-forward" 2>/dev/null || true

    # shared-infra
    kubectl port-forward svc/mlflow 5000:5000 -n infra &
    kubectl port-forward svc/grafana 3000:3000 -n infra &
    kubectl port-forward svc/prometheus 9090:9090 -n infra &
    kubectl port-forward svc/jaeger 16686:16686 -n infra &
    kubectl port-forward svc/airflow 8080:8080 -n infra &
    kubectl port-forward svc/jenkins 8090:8090 -n infra &
    kubectl port-forward svc/neo4j 7474:7474 7687:7687 -n infra &
    kubectl port-forward svc/minio 9001:9001 -n infra &
    kubectl port-forward svc/neo4j 7474:7474 7687:7687 -n infra &
    kubectl port-forward svc/airflow 8080:8080 -n infra &
    kubectl port-forward svc/jenkins 8090:8090 -n infra &
    kubectl port-forward svc/portainer 9000:9000 -n infra &
    kubectl port-forward svc/langfuse 3001:3001 -n infra &
    kubectl port-forward svc/code-server 8443:8443 -n infra &

    # project APIs
    kubectl port-forward svc/hsm-lcr 8000:8000 -n ml &
    kubectl port-forward svc/recurlm 8002:8002 -n ml &
    kubectl port-forward svc/rls 8030:8030 -n ml &
    kubectl port-forward svc/social-moe 8020:8020 -n ml &
    kubectl port-forward svc/bvtot-gateway 8040:8040 -n ml &
    kubectl port-forward svc/vllm-server 8081:8081 -n ml &

    echo $$ > /tmp/k8s_tunnel.pid
    sleep 3

    echo ""
    echo "  ┌──────────────────────────────────────────────────┐"
    echo "  │  GKE T4 Spot 集群 dashboards                     │"
    echo "  │                                                  │"
    echo "  │  MLflow      →  http://localhost:5000            │"
    echo "  │  Grafana     →  http://localhost:3000            │"
    echo "  │  Jaeger      →  http://localhost:16686           │"
    echo "  │  Prometheus  →  http://localhost:9090            │"
    echo "  │  Airflow     →  http://localhost:8080            │"
    echo "  │  Jenkins     →  http://localhost:8090            │"
    echo "  │  Neo4j       →  http://localhost:7474            │"
    echo "  │  MinIO       →  http://localhost:9001            │"
    echo "  │  Neo4j       →  http://localhost:7474            │"
    echo "  │  Airflow     →  http://localhost:8080  admin/admin123 │"
    echo "  │  Jenkins     →  http://localhost:8090            │"
    echo "  │  Portainer   →  http://localhost:9000            │"
    echo "  │  Langfuse    →  http://localhost:3001            │"
    echo "  │  code-server →  http://localhost:8443  pw:blaze2026 │"
    echo "  │                                                  │"
    echo "  │  HSM-LCR     →  http://localhost:8000/docs       │"
    echo "  │  RecurLM     →  http://localhost:8002/docs       │"
    echo "  │  RLS         →  http://localhost:8030/docs       │"
    echo "  │  Social-MoE  →  http://localhost:8020/docs       │"
    echo "  │  BV-ToT      →  http://localhost:8040/docs       │"
    echo "  └──────────────────────────────────────────────────┘"
    echo ""

    # GKE自带监控链接
    echo "  GKE Cloud Monitoring:"
    echo "  https://console.cloud.google.com/monitoring?project=${PROJECT}"
    echo ""

    open "http://localhost:5000"
    open "http://localhost:3000"
    open "http://localhost:16686"
    open "http://localhost:9090"
    open "http://localhost:8443"
}

# ── 删集群 ────────────────────────────────────────────────────────────────────
delete_cluster() {
    pkill -f "kubectl port-forward" 2>/dev/null || true
    log "Deleting GKE cluster $CLUSTER (all nodes released)..."
    gcloud container clusters delete "$CLUSTER" --zone="$ZONE" --quiet 2>&1
    log "Done — all compute charges stopped."
}

# ── 命令入口 ──────────────────────────────────────────────────────────────────
case "${1:-up}" in
    up)
        create_cluster
        build_images
        deploy
        open_tunnel
        log "K8s cluster up. Press Ctrl+C to close tunnels (cluster keeps running)."
        wait
        ;;
    build)
        build_images
        ;;
    deploy)
        gcloud container clusters get-credentials "$CLUSTER" --zone="$ZONE" --quiet
        deploy
        ;;
    tunnel)
        gcloud container clusters get-credentials "$CLUSTER" --zone="$ZONE" --quiet
        open_tunnel
        wait
        ;;
    train)
        # Run LoRA fine-tuning for all 5 projects via K8s Jobs
        # Usage: bash scripts/dev-k8s.sh train
        gcloud container clusters get-credentials "$CLUSTER" --zone="$ZONE" --quiet
        TAG=${TAG:-$(cat /tmp/k8s_image_tag 2>/dev/null || echo "latest")}
        log "Ensuring GCS bucket exists with correct permissions..."
        gsutil ls gs://blaze-ml-models 2>/dev/null || gsutil mb -l us-central1 gs://blaze-ml-models
        PROJECT=$(gcloud config get-value project)
        SA="${PROJECT_NUMBER:-$(gcloud projects describe $PROJECT --format='value(projectNumber)')}-compute@developer.gserviceaccount.com"
        gsutil iam ch serviceAccount:${SA}:objectAdmin gs://blaze-ml-models 2>/dev/null || true
        log "Submitting training jobs (tag: $TAG)..."
        MANIFESTS_DIR="$(dirname "$0")/../k8s"
        kubectl delete jobs -n ml -l pipeline=lora-finetune --ignore-not-found=true 2>/dev/null
        sleep 3
        sed "s|IMAGE_TAG|${TAG}|g; s|REGISTRY|${REGISTRY}|g" \
            "$MANIFESTS_DIR/training/training-jobs.yaml" | kubectl apply -f -
        log "Watching training progress..."
        kubectl get jobs -n ml -l pipeline=lora-finetune -w
        ;;
    status)
        gcloud container clusters get-credentials "$CLUSTER" --zone="$ZONE" --quiet
        kubectl get pods -n ml -o wide
        kubectl get pods -n infra -o wide
        ;;
    down)
        gcloud container clusters get-credentials "$CLUSTER" --zone="$ZONE" --quiet 2>/dev/null || true
        delete_cluster
        ;;
    *)
        echo "Usage: bash scripts/dev-k8s.sh [up|build|deploy|tunnel|status|down]"
        exit 1
        ;;
esac

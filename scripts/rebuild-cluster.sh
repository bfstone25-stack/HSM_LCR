#!/usr/bin/env bash
# rebuild-cluster.sh
# 从零重建blaze-k8s GKE集群并部署所有生产MLOps服务
# 包含: infra (MLflow/Grafana/Prometheus/Jaeger/Airflow/Jenkins/Neo4j/MinIO/Langfuse/Portainer)
#       ml (5个inference services)
#       training (LoRA training + eval jobs)
#
# 使用: ./scripts/rebuild-cluster.sh [IMAGE_TAG]
# 例如: ./scripts/rebuild-cluster.sh 20260618-0250

set -euo pipefail

GCP_PROJECT="advance-verve-475614-q4"
GKE_CLUSTER="blaze-k8s"
GKE_ZONE="us-central1-a"
REGISTRY="us-central1-docker.pkg.dev/${GCP_PROJECT}/gpu-ml"
IMAGE_TAG="${1:-latest}"

echo "=== 重建 ${GKE_CLUSTER} ==="
echo "IMAGE_TAG: ${IMAGE_TAG}"
echo ""

# ── 1. 创建集群 (如果不存在) ───────────────────────────────────────────────────
if ! gcloud container clusters describe ${GKE_CLUSTER} --zone=${GKE_ZONE} --quiet &>/dev/null; then
    echo "[1/8] 创建GKE集群..."
    gcloud container clusters create ${GKE_CLUSTER} \
        --zone=${GKE_ZONE} \
        --num-nodes=2 \
        --machine-type=e2-standard-2 \
        --enable-autoscaling --min-nodes=0 --max-nodes=3 \
        --enable-ip-alias \
        --workload-pool=${GCP_PROJECT}.svc.id.goog \
        --quiet
    echo "  ✓ 集群已创建"
else
    echo "[1/8] 集群已存在，扩展节点..."
    gcloud container clusters resize ${GKE_CLUSTER} \
        --node-pool=default-pool --num-nodes=2 \
        --zone=${GKE_ZONE} --quiet
fi

# ── 2. 获取credentials ─────────────────────────────────────────────────────────
echo "[2/8] 配置kubectl..."
gcloud container clusters get-credentials ${GKE_CLUSTER} --zone=${GKE_ZONE} --project=${GCP_PROJECT}

# ── 1b. 创建T4 GPU节点池 (如果不存在) ────────────────────────────────────────
echo "[1b] 检查T4 GPU节点池..."
if ! gcloud container node-pools describe t4-gpu-spot --cluster=${GKE_CLUSTER} --zone=${GKE_ZONE} --quiet &>/dev/null; then
    echo "  创建t4-gpu-spot节点池..."
    gcloud container node-pools create t4-gpu-spot \
        --cluster=${GKE_CLUSTER} --zone=${GKE_ZONE} \
        --machine-type=n1-standard-4 \
        --accelerator=type=nvidia-tesla-t4,count=1 \
        --num-nodes=1 --spot \
        --disk-size=100GB --disk-type=pd-standard \
        --enable-autoscaling --min-nodes=0 --max-nodes=1 \
        --node-taints=nvidia.com/gpu=present:NoSchedule \
        --scopes=cloud-platform \
        --quiet
    echo "  ✓ T4 GPU节点池已创建"
else
    echo "  ✓ T4 GPU节点池已存在"
fi

# ── 2b. 配置Workload Identity + 授权GCS (必须，否则eval pod 403) ──────────────
echo "[2b] 配置Workload Identity和GCS权限..."
PROJECT_NUMBER=$(gcloud projects describe ${GCP_PROJECT} --format="value(projectNumber)")
SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
# 授权bucket访问
gcloud storage buckets add-iam-policy-binding gs://blaze-ml-models \
    --member="serviceAccount:${SA}" --role=roles/storage.objectAdmin --quiet 2>/dev/null || true
# 配置WI: 允许ml/default KSA使用compute SA
kubectl annotate serviceaccount default -n ml \
    iam.gke.io/gcp-service-account=${SA} --overwrite 2>/dev/null || true
gcloud iam service-accounts add-iam-policy-binding ${SA} \
    --role=roles/iam.workloadIdentityUser \
    --member="serviceAccount:${GCP_PROJECT}.svc.id.goog[ml/default]" \
    --project=${GCP_PROJECT} --quiet 2>/dev/null || true
echo "  ✓ WI: ml/default -> ${SA} -> storage.objectAdmin"

# ── 3. 创建Namespaces ─────────────────────────────────────────────────────────
echo "[3/8] 创建Namespaces..."
kubectl create namespace infra --dry-run=client -o yaml | kubectl apply -f -
kubectl create namespace ml --dry-run=client -o yaml | kubectl apply -f -
echo "  ✓ Namespaces: infra, ml"

# ── 4. 创建PVCs ──────────────────────────────────────────────────────────────
echo "[4/8] 创建PVCs..."
kubectl apply -f k8s/infra/persistent-volumes.yaml
echo "  ✓ PVCs: postgres-data, prometheus-data, grafana-data, neo4j-data, mlflow-artifacts"

# ── 5. 部署infra服务 ──────────────────────────────────────────────────────────
echo "[5/8] 部署infra服务 (Redis, Postgres, MLflow, Prometheus, Grafana, Jaeger, MinIO, Neo4j, Airflow, Jenkins, Langfuse, Portainer)..."
kubectl apply -f k8s/infra/shared-infra.yaml -n infra

# 等待Postgres (其他服务依赖它)
echo "  等待Postgres就绪..."
kubectl wait deployment/postgres -n infra --for=condition=available --timeout=120s

# 创建Airflow和Langfuse数据库
echo "  初始化Postgres数据库..."
sleep 10
kubectl exec -n infra deploy/postgres -- psql -U admin -d mlflow -c \
    "CREATE DATABASE airflow OWNER admin;" 2>/dev/null || echo "  (airflow db已存在)"
kubectl exec -n infra deploy/postgres -- psql -U admin -d mlflow -c \
    "CREATE DATABASE langfuse OWNER admin;" 2>/dev/null || echo "  (langfuse db已存在)"

echo "  ✓ Infra服务部署完成"

# ── 6. 应用Airflow DAG ────────────────────────────────────────────────────────
echo "[6/8] 部署Airflow DAG ConfigMaps..."
kubectl apply -f k8s/infra/airflow-training-dag.yaml -n infra
# 持久化: general_mlops_pipeline (总编排DAG) + 5个项目daily DAG
# 由 shared-infra 的 initContainer 从 /project-dags 拷入 dags 目录，扛住pod重启
kubectl apply -f k8s/infra/airflow-project-dags.yaml -n infra

# 等待Airflow就绪再加载DAG
kubectl wait deployment/airflow -n infra --for=condition=available --timeout=180s || true
# 把DAG文件复制到Airflow DAGs目录
AIRFLOW_POD=$(kubectl get pod -n infra -l app=airflow -o name 2>/dev/null | head -1)
if [ -n "${AIRFLOW_POD}" ]; then
    kubectl exec -n infra ${AIRFLOW_POD} -- mkdir -p /opt/airflow/dags
    kubectl cp k8s/infra/ infra/${AIRFLOW_POD#pod/}:/opt/airflow/dags/ --no-preserve=true 2>/dev/null || true
fi
echo "  ✓ Airflow DAG已配置"

# ── 7. 部署ML inference services ─────────────────────────────────────────────
echo "[7/8] 部署ML inference services..."
sed "s|REGISTRY/hsm-lcr:IMAGE_TAG|${REGISTRY}/hsm-lcr:${IMAGE_TAG}|g; \
     s|REGISTRY/recurlm:IMAGE_TAG|${REGISTRY}/recurlm:${IMAGE_TAG}|g; \
     s|REGISTRY/rls:IMAGE_TAG|${REGISTRY}/rls:${IMAGE_TAG}|g; \
     s|REGISTRY/social-moe:IMAGE_TAG|${REGISTRY}/social-moe:${IMAGE_TAG}|g; \
     s|REGISTRY/bvtot-gateway:IMAGE_TAG|${REGISTRY}/bvtot-gateway:${IMAGE_TAG}|g" \
    k8s/ml/projects.yaml | kubectl apply -f - -n ml
echo "  ✓ ML services已部署"

# ── 8. 初始化Neo4j知识图谱 ────────────────────────────────────────────────────
echo "[8/8] 初始化Neo4j RLS知识图谱..."
kubectl wait deployment/neo4j -n infra --for=condition=available --timeout=120s || true
sleep 15
NEO4J_POD=$(kubectl get pod -n infra -l app=neo4j -o name | head -1 | cut -d/ -f2)
if [ -n "${NEO4J_POD}" ]; then
    kubectl cp scripts/neo4j-init-rls.cypher infra/${NEO4J_POD}:/var/lib/neo4j/import/rls_init.cypher
    NODE_COUNT=$(kubectl exec -n infra ${NEO4J_POD} -- cypher-shell -u neo4j -p password \
        "MATCH (n) RETURN count(n) as c" --format plain 2>/dev/null | tail -1 || echo "0")
    if [ "${NODE_COUNT}" = "0" ] || [ "${NODE_COUNT}" = "c" ]; then
        kubectl exec -n infra ${NEO4J_POD} -- cypher-shell -u neo4j -p password \
            --file /var/lib/neo4j/import/rls_init.cypher 2>&1 | tail -3
        echo "  ✓ RLS知识图谱已加载 (25药物 + 10通路 + 15基因)"
    else
        echo "  ✓ Neo4j已有数据 (${NODE_COUNT} 节点)"
    fi
fi

echo ""
echo "=== 集群重建完成 ==="
echo ""
echo "下一步:"
echo "  ./scripts/open-dashboards.sh   # 打开所有10个dashboard"
echo "  # 在Airflow触发 lora_finetune_pipeline DAG"
echo "  # 或手动: kubectl apply -f k8s/training/training-jobs.yaml -n ml"
echo ""
kubectl get pods -n infra
echo ""
kubectl get pods -n ml

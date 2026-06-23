# MLOps Pipeline Runbook — blaze-k8s
> **Production级别MLOps系统 — 完整操作手册**

## 集群信息
- **Cluster**: `blaze-k8s`, zone: `us-central1-a`, project: `advance-verve-475614-q4`
- **GPU node pool**: `t4-gpu-spot` (n1-standard-4 + T4, Spot ~$0.38/h)
- **System node pool**: `system-spot-pool` (e2-standard-2 Spot, ~$0.05/h each)
- **Registry**: `us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml/trainer`
- **GCS bucket**: `gs://blaze-ml-models/` (adapters + eval results，长期存储)
- **SSH Linux VM**: `ssh pop-os` (无密码，user: frankstone, path: ~/Documents/Projects/hsm_lcr)

---

## 架构总览

```
GitHub Push → Jenkins CI/CD
    ↓
  pop-os Linux VM (Docker build)
    ↓
  Artifact Registry (us-central1)
    ↓
  GKE blaze-k8s
    ├── infra namespace: 10个Dashboard
    │   ├── MLflow (实验记录)      :5000
    │   ├── Grafana (可视化)       :3000
    │   ├── Prometheus (metrics)   :9090
    │   ├── Jaeger (追踪)          :16686
    │   ├── Airflow (编排)         :8080
    │   ├── Jenkins (CI/CD)        :8090
    │   ├── Neo4j (RLS知识图谱)    :7474
    │   ├── MinIO (对象存储)       :9001
    │   ├── Portainer (Docker管理) :9000
    │   └── Langfuse (LLM追踪)    :3001
    └── ml namespace: 5个inference services
        ├── hsm-lcr    (医学推理, Neo4j + Milvus)
        ├── recurlm    (递归LM)
        ├── rls        (药物推理, Neo4j知识图谱)
        ├── social-moe (社交MoE)
        └── bvtot-gateway (BranchVerify-ToT)

GCS长期存储:
    gs://blaze-ml-models/
        ├── */lora-adapter-v3/     ← LoRA adapters (25M params each)
        ├── */eval-results-v3.json ← Eval results (500 prompts each)
        ├── reports/               ← Pipeline汇总报告
        └── backups/               ← cluster关闭前的完整数据备份
```

---

## 1. 快速启动（一键重建）

```bash
# 重建cluster + 部署所有服务 + 初始化Neo4j
./scripts/rebuild-cluster.sh 20260618-0250

# 打开所有10个dashboard
./scripts/open-dashboards.sh
```

---

## 2. 手动启动（分步骤）

```bash
# 扩系统节点
gcloud container clusters resize blaze-k8s --node-pool=system-spot-pool --num-nodes=2 --zone=us-central1-a --quiet

# 等节点Ready
kubectl get nodes -w

# 创建PVCs (数据持久化，pod重启后不丢)
kubectl apply -f k8s/infra/persistent-volumes.yaml

# 部署infra
kubectl apply -f k8s/infra/shared-infra.yaml -n infra

# 初始化Postgres (首次启动)
sleep 30
kubectl exec -n infra deploy/postgres -- psql -U admin -d mlflow -c "CREATE DATABASE airflow OWNER admin;" 2>/dev/null || true
kubectl exec -n infra deploy/postgres -- psql -U admin -d mlflow -c "CREATE DATABASE langfuse OWNER admin;" 2>/dev/null || true

# 初始化Neo4j RLS知识图谱 (首次启动或数据丢失时)
NEO4J_POD=$(kubectl get pod -n infra -l app=neo4j -o name | head -1 | cut -d/ -f2)
kubectl cp scripts/neo4j-init-rls.cypher infra/$NEO4J_POD:/var/lib/neo4j/import/rls_init.cypher
kubectl exec -n infra $NEO4J_POD -- cypher-shell -u neo4j -p password --file /var/lib/neo4j/import/rls_init.cypher

# 验证
kubectl get pods -n infra
kubectl get pods -n ml
```

---

## 3. 打开10个Dashboard

```bash
./scripts/open-dashboards.sh
```

或手动:
```bash
pkill -f "kubectl port-forward" 2>/dev/null
kubectl port-forward svc/mlflow 5000:5000 -n infra &
kubectl port-forward svc/grafana 3000:3000 -n infra &
kubectl port-forward svc/prometheus 9090:9090 -n infra &
kubectl port-forward svc/jaeger 16686:16686 -n infra &
kubectl port-forward svc/airflow 8080:8080 -n infra &
kubectl port-forward svc/jenkins 8090:8090 -n infra &
kubectl port-forward svc/neo4j 7474:7474 7687:7687 -n infra &
kubectl port-forward svc/minio 9001:9001 -n infra &
kubectl port-forward svc/portainer 9000:9000 -n infra &
kubectl port-forward svc/langfuse 3001:3001 -n infra &
```

| Dashboard | URL | 凭据 |
|-----------|-----|------|
| MLflow | http://localhost:5000 | 无 |
| Grafana | http://localhost:3000 | admin/admin |
| Prometheus | http://localhost:9090 | 无 |
| Jaeger | http://localhost:16686 | 无 |
| Airflow | http://localhost:8080 | admin/admin123 |
| Jenkins | http://localhost:8090 | admin (首次配置) |
| Neo4j | http://localhost:7474 | neo4j/password |
| MinIO | http://localhost:9001 | minioadmin/minioadmin |
| Portainer | http://localhost:9000 | admin/admin |
| Langfuse | http://localhost:3001 | 首次注册 |

---

## 4. 跑训练（LoRA Fine-tuning）

### 方式A: 通过Airflow DAG（推荐）
1. 打开 http://localhost:8080 (Airflow)
2. 找到 `lora_finetune_pipeline` DAG
3. 点 ▶ 触发，DAG会自动: scale GPU节点 → 并行训练5个项目 → 并行eval → 生成报告 → scale GPU到0

### 方式B: 手动kubectl
```bash
# 扩GPU节点
gcloud container clusters resize blaze-k8s --node-pool=t4-gpu-spot --num-nodes=1 --zone=us-central1-a --quiet

# 部署训练jobs
IMAGE_TAG=20260618-0250
REGISTRY=us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml
sed "s|REGISTRY/trainer:IMAGE_TAG|$REGISTRY/trainer:$IMAGE_TAG|g" k8s/training/training-jobs.yaml | kubectl apply -f - -n ml

# 监控
kubectl get jobs -n ml -w
kubectl logs -n ml -l pipeline=lora-finetune -f
```

### 方式C: 通过Jenkins CI/CD（代码push触发）
1. git push到main分支
2. Jenkins自动: lint → test → SSH pop-os build → push Artifact Registry → deploy GKE

---

## 5. 跑Eval

```bash
# 更新eval ConfigMap (如果只改了脚本)
kubectl create configmap run-eval-script --from-file=run_eval.py=training/run_eval.py -n ml --dry-run=client -o yaml | kubectl apply -f -

# 部署eval jobs
IMAGE_TAG=20260618-0250
REGISTRY=us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml
sed "s|REGISTRY/trainer:IMAGE_TAG|$REGISTRY/trainer:$IMAGE_TAG|g" k8s/training/eval-jobs.yaml | kubectl apply -f - -n ml

# 从GCS读结果
for p in hsm-lcr recurlm rls social-moe bvtot; do
    gsutil cat gs://blaze-ml-models/$p/eval-results-v3.json | python3 -c \
        "import sys,json; d=json.load(sys.stdin); s=d['summary']; print(f'[$p] Base={s[\"base_score_mean\"]:.3f} LoRA={s[\"lora_score_mean\"]:.3f} delta={s[\"score_improvement\"]:+.3f}')"
done
```

**最新eval结果 (lora-adapter-v3, 500 prompts)**:
| Project | Base | LoRA | Delta | 备注 |
|---------|------|------|-------|------|
| HSM-LCR | 0.873 | 0.719 | -0.154 | keyword scoring不适合专业知识 |
| RecurLM | 0.844 | 0.714 | -0.130 | TinyLlama 1.1B通用能力下降 |
| RLS | (待补全) | - | - | - |
| Social-MoE | - | - | - | - |
| BV-ToT | - | - | - | - |

---

## 6. Build新镜像（改了依赖时）

```bash
# 必须在Linux VM build (不能在Mac，CUDA/pip依赖冲突)
NEW_TAG=$(date +%Y%m%d-%H%M)
REGISTRY=us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml
ssh pop-os "
  export PATH=\$PATH:\$HOME/google-cloud-sdk/bin
  cd ~/Documents/Projects/hsm_lcr
  git fetch origin k8s-cloud && git reset --hard origin/k8s-cloud
  docker build -f training/Dockerfile -t $REGISTRY/trainer:$NEW_TAG .
  gcloud auth configure-docker us-central1-docker.pkg.dev --quiet
  docker push $REGISTRY/trainer:$NEW_TAG
  echo IMAGE_PUSHED=$NEW_TAG
"
```

---

## 7. 关闭集群（数据安全版）

```bash
# 一键关闭 (自动export数据到GCS再scale到0)
./scripts/shutdown-cluster.sh
```

或手动:
```bash
# 先导出数据
./scripts/export-cluster-data.sh

# 再关节点
kubectl scale deployment --all -n infra --replicas=0
kubectl scale deployment --all -n ml --replicas=0
gcloud container clusters resize blaze-k8s --node-pool=t4-gpu-spot --num-nodes=0 --zone=us-central1-a --quiet
gcloud container clusters resize blaze-k8s --node-pool=system-spot-pool --num-nodes=0 --zone=us-central1-a --quiet
```

---

## 8. Mac本地查看Dashboard (cluster关闭后)

```bash
# 从GCS读取备份数据，启动本地Docker服务，打开浏览器
./scripts/start-local-dashboards.sh
```

10个服务都在本地Docker运行，URL与GKE一致。

---

## 9. GCS永久资产

```
gs://blaze-ml-models/
├── hsm-lcr/
│   ├── lora-adapter-v2/    # 500样本训练
│   ├── lora-adapter-v3/    # 3000样本训练 ✅最新
│   ├── eval-results-v2.json
│   └── eval-results-v3.json
├── recurlm/   （同上）
├── rls/       （同上）
├── social-moe/（同上）
├── bvtot/     （同上）
├── reports/   # Pipeline汇总报告 (JSON)
└── backups/   # cluster关闭前的完整数据备份
    ├── LATEST             # 最新备份路径
    └── 20260618-0300/
        ├── postgres-dump.sql
        ├── prometheus-snapshot.tar.gz
        └── neo4j-dump.dump
```

---

## 10. Debugging记录（踩过的坑）

### ❌ gsutil在容器内失败
**原因**: 容器内gsutil没有gcloud auth  
**解决**: 改用Python `google-cloud-storage` SDK（自动使用GKE metadata server认证）

### ❌ Python stdout日志看不到
**原因**: Python默认block-buffered  
**解决**: `PYTHONUNBUFFERED: "1"` 加到所有eval job env vars

### ❌ f-string里有反斜杠 (Python 3.11)
**原因**: Python 3.12+才支持f-string里有反斜杠  
**解决**: 提取为变量: `items = ', '.join(...); f"result: {items}"`

### ❌ 关节点后NAP节点不消失
**原因**: 运行中的pod让cluster autoscaler补NAP节点  
**解决**: 必须先 `kubectl scale deployment --all -n infra --replicas=0` 再resize

### ❌ Airflow CrashLoopBackOff
**原因**: `database "airflow" does not exist`  
**解决**: `kubectl exec -n infra deploy/postgres -- psql -U admin -d mlflow -c "CREATE DATABASE airflow OWNER admin;"`

### ❌ Langfuse REDIS_PORT NaN错误
**原因**: REDIS_PORT env var未设置  
**解决**: shared-infra.yaml已添加 `REDIS_HOST` + `REDIS_PORT: "6379"`

### ❌ Grafana/Prometheus PVC权限错误
**原因**: 默认用root写入, PVC需要特定UID  
**解决**: Grafana `fsGroup: 472, runAsUser: 472`; Prometheus `fsGroup: 65534`

### ❌ Neo4j YAML语法错误 (duplicate containers key)
**原因**: shared-infra.yaml里neo4j spec有两个`containers:`  
**解决**: 已修复，删除重复的`containers: enableServiceLinks: false`行

### ❌ score regression (Base > LoRA)
**原因**: TinyLlama-1.1B太小，domain training降低通用能力；keyword-matching不能捕捉专业知识改进  
**分析**: 正常现象，需要更大基础模型 + 更好的eval metric

---

## 11. 镜像版本记录

| Tag | 时间 | 内容 |
|-----|------|------|
| 20260617-0913 | Day1 | 基础版，500样本inline数据 |
| 20260618-0202 | Day2 | +google-cloud-storage SDK, +datasets包, +run_eval.py |
| 20260618-0250 | Day2 | 修复social_moe_data.py Python3.11 f-string语法错误 ✅最新 |

---

## 12. 费用参考

| 场景 | 节点 | 费用/小时 |
|------|------|---------|
| 完全关闭 | 0 | $0 |
| 仅应用+dashboard | 2-3x e2-std-2 Spot | ~$0.13 |
| 训练/eval中 | +1x T4 Spot | +$0.38 |
| 峰值（3x T4） | | +$1.14 |
| GCS存储 | ~500MB adapters | ~$0.01/月 |
| Cluster管理费 | 第一个cluster免费 | $0 |

**结论：CUD（承诺使用折扣）不适合间歇训练，Spot是最优选择。**

---

## 13. Production MLOps组件

| 组件 | 功能 | 状态 |
|------|------|------|
| MLflow | 实验tracking (loss, metrics, 超参) | ✅ 运行中 |
| Grafana | 实时metrics可视化 | ✅ 已配置数据源 |
| Prometheus | 采集5个inference service metrics | ✅ 有PVC持久化 |
| Jaeger | 分布式追踪 (OTel → Jaeger) | ✅ 所有service已配置OTEL endpoint |
| Airflow | Pipeline编排 (KubernetesPodOperator) | ✅ DAG重写完成 |
| Jenkins | CI/CD (pop-os build → GKE deploy) | ✅ Jenkinsfile完整 |
| Neo4j | RLS药物知识图谱 (25药物+10通路+15基因) | ✅ Cypher初始化脚本 |
| MinIO | 本地对象存储 | ✅ |
| Langfuse | LLM调用可观测 (prompt/response/latency) | ✅ SDK已集成到serving/api.py |
| Portainer | Docker/K8s管理界面 | ✅ admin/admin预设 |

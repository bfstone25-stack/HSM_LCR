# MLOps Pipeline Runbook — blaze-k8s

## 集群信息
- **Cluster**: `blaze-k8s`, zone: `us-central1-a`, project: `advance-verve-475614-q4`
- **GPU node pool**: `t4-gpu-spot` (n1-standard-4 + T4, Spot ~$0.38/h)
- **System node pool**: `system-spot-pool` (e2-standard-2 Spot, ~$0.05/h each)
- **Registry**: `us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml/trainer`
- **GCS bucket**: `gs://blaze-ml-models/` (adapters + eval results，长期存储)
- **SSH Linux VM**: `ssh pop-os` (无密码，用于build Docker镜像)

---

## 1. 启动集群（从0开始）

```bash
# 扩系统节点（应用服务 + dashboards）
gcloud container clusters resize blaze-k8s --node-pool=system-spot-pool --num-nodes=2 --zone=us-central1-a --quiet

# 等节点Ready
kubectl get nodes -w

# 验证应用pod都起来了
kubectl get pods -n ml
kubectl get pods -n infra
```

---

## 2. 打开10个Dashboard（每次启动后）

```bash
# 杀掉旧的port-forward
pkill -f "kubectl port-forward" 2>/dev/null

# 启动所有port-forward
kubectl port-forward svc/mlflow 5000:5000 -n infra &
kubectl port-forward svc/grafana 3000:3000 -n infra &
kubectl port-forward svc/prometheus 9090:9090 -n infra &
kubectl port-forward svc/jaeger 16686:16686 -n infra &
kubectl port-forward svc/airflow 8080:8080 -n infra &
kubectl port-forward svc/jenkins 8090:8090 -n infra &
kubectl port-forward svc/neo4j 7474:7474 -n infra &
kubectl port-forward svc/minio 9001:9001 -n infra &
kubectl port-forward svc/portainer 9000:9000 -n infra &
kubectl port-forward svc/langfuse 3001:3001 -n infra &

sleep 5

# 打开浏览器
open http://localhost:5000   # MLflow
open http://localhost:3000   # Grafana
open http://localhost:9090   # Prometheus
open http://localhost:16686  # Jaeger
open http://localhost:8080   # Airflow
open http://localhost:8090   # Jenkins
open http://localhost:7474   # Neo4j
open http://localhost:9001   # MinIO
open http://localhost:9000   # Portainer
open http://localhost:3001   # Langfuse
```

---

## 3. 跑训练（LoRA Fine-tuning）

### 3a. 如果只改了脚本（不改依赖）→ 用ConfigMap注入，无需重build镜像

```bash
# 更新训练脚本ConfigMap
kubectl delete configmap train-lora-script -n ml 2>/dev/null
kubectl create configmap train-lora-script --from-file=train_lora.py=training/train_lora.py -n ml

# 扩GPU节点
gcloud container clusters resize blaze-k8s --node-pool=t4-gpu-spot --num-nodes=1 --zone=us-central1-a --quiet

# 部署训练jobs（替换镜像tag）
IMAGE_TAG=20260618-0250  # 最新tag
REGISTRY=us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml
sed "s|REGISTRY/trainer:IMAGE_TAG|$REGISTRY/trainer:$IMAGE_TAG|g" k8s/training/training-jobs.yaml | kubectl apply -f - -n ml

# 监控
kubectl get pods -n ml -w
kubectl logs <pod-name> -n ml -f
```

### 3b. 如果改了依赖或datasets包 → 在Linux VM重build镜像

```bash
# 在Linux VM build（必须在Linux上build，不能在Mac）
NEW_TAG=$(date +%Y%m%d-%H%M)
REGISTRY=us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml
ssh pop-os "
  cd ~/Documents/Projects/hsm_lcr &&
  git fetch origin k8s-cloud && git reset --hard origin/k8s-cloud &&
  export PATH=\$PATH:\$HOME/google-cloud-sdk/bin &&
  docker build -f training/Dockerfile -t $REGISTRY/trainer:$NEW_TAG . &&
  gcloud auth configure-docker us-central1-docker.pkg.dev --quiet &&
  docker push $REGISTRY/trainer:$NEW_TAG &&
  echo IMAGE_PUSHED=$NEW_TAG
"
# 然后用新tag部署（同3a）
```

**⚠️ 重要：镜像只能在Linux VM上build，不能在Mac上build（CUDA/pip依赖冲突）**

---

## 4. 跑Eval

```bash
# 更新eval脚本ConfigMap
kubectl delete configmap run-eval-script -n ml 2>/dev/null
kubectl create configmap run-eval-script --from-file=run_eval.py=training/run_eval.py -n ml

# eval-jobs.yaml 关键env vars:
#   ADAPTER_VERSION: lora-adapter-v2 / lora-adapter-v3
#   N_EXPERIMENTS: 50 / 500
#   PYTHONUNBUFFERED: "1"  ← 必须加，否则看不到日志

# 扩GPU节点（如果还没扩）
gcloud container clusters resize blaze-k8s --node-pool=t4-gpu-spot --num-nodes=1 --zone=us-central1-a --quiet

# 部署eval jobs
IMAGE_TAG=20260618-0250
REGISTRY=us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml
sed "s|REGISTRY/trainer:IMAGE_TAG|$REGISTRY/trainer:$IMAGE_TAG|g" k8s/training/eval-jobs.yaml | kubectl apply -f - -n ml

# 监控（eval是顺序跑，只有1个GPU节点时）
kubectl get jobs -n ml | grep eval
kubectl logs <running-pod> -n ml -f

# 从GCS读结果
gsutil cat gs://blaze-ml-models/<project>/eval-results-v3.json | python3 -c \
  "import sys,json; d=json.load(sys.stdin); s=d['summary']; print(f\"Base={s['base_score_mean']:.3f} LoRA={s['lora_score_mean']:.3f} delta={s['score_improvement']:+.3f}\")"
```

---

## 5. 关闭集群（节省费用）

```bash
# 第一步：先把所有deployment缩到0（否则pod会迁移到NAP节点，节点不会消失）
kubectl scale deployment --all -n infra --replicas=0
kubectl scale deployment --all -n ml --replicas=0

# 第二步：关GPU节点（最贵）
gcloud container clusters resize blaze-k8s --node-pool=t4-gpu-spot --num-nodes=0 --zone=us-central1-a --quiet

# 第三步：关系统节点
gcloud container clusters resize blaze-k8s --node-pool=system-spot-pool --num-nodes=0 --zone=us-central1-a --quiet

# NAP节点（gke-blaze-k8s-nap-*）会在10-15分钟内自动消失，不用管
```

**⚠️ 两个重要注意事项：**
- **不要依赖自动伸缩器缩容GPU节点，要手动执行！**
- **必须先scale deployment到0，再缩node pool，否则pod会让NAP自动补节点**

---

## 6. 已有的GCS资产（永久存储，不受集群影响）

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
└── bvtot/     （同上）
```

---

## 7. Debugging记录（踩过的坑）

### ❌ gsutil在容器内失败
**症状**: `subprocess.CalledProcessError: gsutil cp returned exit status 1`
**原因**: 容器内gsutil没有gcloud auth，且`capture_output=True`隐藏了错误
**解决**: 改用Python `google-cloud-storage` SDK（自动使用GKE metadata server认证）
```python
from google.cloud import storage
client = storage.Client()
bucket = client.bucket("blaze-ml-models")
for blob in client.list_blobs("blaze-ml-models", prefix=f"{project}/lora-adapter-v3/"):
    blob.download_to_filename(local_path)
```

### ❌ Python stdout日志看不到
**症状**: Pod Running但`kubectl logs`只有1行
**原因**: Python默认block-buffered，pipe时不flush
**解决**: eval-jobs.yaml加环境变量 `PYTHONUNBUFFERED: "1"`

### ❌ f-string里有反斜杠（Python 3.11报错）
**症状**: `SyntaxError: f-string expression part cannot include a backslash`
**原因**: Python 3.12+允许f-string里有反斜杠，但容器用3.11不行
**解决**: 把含反斜杠的表达式提取到变量外
```python
# ❌ 错误
f"result: {', '.join([f'\"{k}\"' for k in keys])}"
# ✅ 正确
items = ', '.join(['"' + k + '"' for k in keys])
f"result: {items}"
```

### ❌ Spot GPU节点扩容失败（backoff）
**症状**: Pending pods + `NotTriggerScaleUp: 2 in backoff after failed scale-up`
**原因**: us-central1-a T4 Spot VM资源不足
**解决**: 手动resize `gcloud container clusters resize ... --num-nodes=N`，或等backoff结束

### ❌ MLflow "No Experiment with id=X exists"
**症状**: Eval pod在metric logging时crash
**原因**: MLflow实验ID变了（多次重试后experiment重建）
**解决**: 重试pod会自动创建新experiment，backoffLimit=1够用

### ❌ RecurLM OOMKilled
**症状**: recurlm deployment pod不断OOMKilled
**原因**: 内存limit太低
**解决**: `kubectl set resources deployment/recurlm -n ml --requests=memory=4Gi --limits=memory=8Gi`

### ❌ 训练job只用了500样本（没有用3000样本datasets包）
**症状**: train_lora.py正常运行但数据集没有扩充
**原因**: 旧镜像没有`training/datasets/`包，import失败fallback到inline数据
**解决**: 重build镜像（包含datasets/目录），或检查PYTHONPATH=/app

### ❌ Airflow无法启动
**症状**: CrashLoopBackOff，`database "airflow" does not exist`
**解决**: `kubectl exec -n infra deploy/postgres -- psql -U admin -d langfuse -c "CREATE DATABASE airflow OWNER admin;"`

### ❌ Langfuse REDIS_PORT NaN错误
**症状**: `Invalid environment variables: { REDIS_PORT: [ 'Expected number, received nan' ] }`
**解决**: `kubectl set env deployment/langfuse -n infra REDIS_PORT=6379 REDIS_HOST=redis.infra.svc.cluster.local`

---

## 8. 镜像版本记录

| Tag | 时间 | 内容 |
|-----|------|------|
| 20260617-0913 | Day1 | 基础版，500样本inline数据 |
| 20260618-0202 | Day2 | +google-cloud-storage SDK, +datasets包, +run_eval.py |
| 20260618-0250 | Day2 | 修复social_moe_data.py Python3.11 f-string语法错误 ✅最新 |

---

## 9. 费用参考

| 场景 | 节点 | 费用/小时 |
|------|------|---------|
| 完全关闭 | 0 | $0 |
| 仅应用+dashboard | 2-3x e2-std-2 Spot | ~$0.13 |
| 训练/eval中 | +1x T4 Spot | +$0.38 |
| 峰值（3x T4） | | +$1.14 |
| GCS存储 | ~500MB adapters | ~$0.01/月 |

**结论：CUD（承诺使用折扣）不适合，间歇训练用Spot最优。**

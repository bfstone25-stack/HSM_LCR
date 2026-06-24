# GKE MLOps Cluster Runbook

> **经验教训汇总**: 每次从零建cluster都遇到问题，这份文档记录所有已验证的配置和坑。

## 基本信息

| 参数 | 值 |
|---|---|
| GCP项目 | `advance-verve-475614-q4` |
| 集群名 | `blaze-k8s` |
| 区域 | `us-central1-a` |
| GCS bucket | `gs://blaze-ml-models/` |
| 镜像仓库 | `us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml/` |
| 最新镜像tag | `20260623-1841` |

---

## 一键Session (推荐)

```bash
# 在 pop-os 上运行 (不要在Mac上运行)
cd ~/Documents/Projects/hsm_lcr
bash scripts/run-full-session.sh 20260623-1841 > /tmp/session.log 2>&1 &
tail -f /tmp/session.log
```

流程: rebuild → pushgateway → configmap → eval×5 → export → delete cluster (~50分钟)

---

## 手动步骤详解

### Step 1: 创建基础集群

```bash
export PATH="$HOME/google-cloud-sdk/bin:$PATH"

gcloud container clusters create blaze-k8s \
    --zone=us-central1-a \
    --num-nodes=2 \
    --machine-type=e2-standard-2 \
    --disk-size=100GB \
    --disk-type=pd-standard \
    --enable-autoscaling --min-nodes=0 --max-nodes=3 \
    --enable-ip-alias \
    --workload-pool=advance-verve-475614-q4.svc.id.goog \
    --quiet
```

**坑**: 不需要 `--node-pool-name` 参数，gcloud 不支持这个flag。

### Step 2: 添加GPU节点池

```bash
gcloud container node-pools create t4-gpu-spot \
    --cluster=blaze-k8s \
    --zone=us-central1-a \
    --machine-type=n1-standard-4 \
    --accelerator=type=nvidia-tesla-t4,count=1 \
    --num-nodes=1 \
    --spot \
    --disk-size=100GB \
    --disk-type=pd-standard \
    --enable-autoscaling --min-nodes=0 --max-nodes=1 \
    --node-taints=nvidia.com/gpu=present:NoSchedule \
    --scopes=cloud-platform \
    --quiet
```

**坑0 - GCS权限403**: 不加`--scopes=cloud-platform`，eval pod无法读写GCS（下载adapter/上传结果全部403）。这是最容易漏的坑。

**坑1 - SSD配额**: 默认disk是SSD，us-central1 限额500GB会超。必须用 `--disk-type=pd-standard`（HDD）。

**坑2 - disk太小**: 50GB会触发disk pressure taint导致pod无法调度。必须 `--disk-size=100GB`。

**坑3 - 孤儿`--spot`**: 修改脚本时如果删了 `--node-pool-name` 行但留了 `--spot \`，shell会把它当命令执行报错。

### Step 3: 获取credentials并部署

```bash
gcloud container clusters get-credentials blaze-k8s \
    --zone=us-central1-a --project=advance-verve-475614-q4

bash scripts/rebuild-cluster.sh 20260623-1841
```

### Step 4: GPU eval前必须做的事

```bash
# 4a. 缩掉vllm-server (它会占用唯一的T4)
kubectl scale deployment --all -n ml --replicas=0
# 等旧pod完全消失，否则GPU还被占着
kubectl wait pods --all -n ml --for=delete --timeout=120s 2>/dev/null || true

# 4b. 部署Pushgateway (eval job推metrics到Prometheus)
kubectl apply -n infra -f k8s/infra/pushgateway.yaml  # 或用run-full-session.sh内嵌的

# 4c. 部署eval ConfigMap (eval脚本挂载到pod里)
kubectl apply -f k8s/training/run-eval-configmap.yaml

# 4d. 创建HF模型缓存PVC
kubectl apply -n ml -f k8s/training/hf-cache-pvc.yaml
```

**坑 - dcgm-exporter**: GKE系统DaemonSet，只用CPU不用GPU，不需要删除。
**坑 - 旧terminating pod**: GPU资源在pod完全消失前一直被占。要等wait。

### Step 5: 运行Eval Jobs

```bash
# 每次只跑一个project，避免GPU竞争
IMAGE="us-central1-docker.pkg.dev/advance-verve-475614-q4/gpu-ml/trainer:20260623-1841"

for PROJECT in hsm-lcr recurlm rls social-moe bvtot; do
    kubectl delete job eval-${PROJECT} -n ml --ignore-not-found
    # eval-jobs.yaml里N_EXPERIMENTS=50
    kubectl apply -f k8s/training/eval-jobs.yaml -n ml
    kubectl wait job/eval-${PROJECT} -n ml --for=condition=complete --timeout=600s
done
```

**坑 - f-string引号**: Python < 3.12不能在f-string里用同类型引号。  
`f"{r['delta']}"` 会SyntaxError。要用临时变量：
```python
md = sum(x["delta"] for x in results) / len(results)
print(f"mean_delta={md:.3f}")
```

**坑 - YAML heredoc**: shell heredoc会剥掉单引号。写Python脚本要用Python文件写(`python3 -c "open(...).write(...)"`)，不能用shell heredoc。

**坑 - backoffLimit**: 设为0防止失败后重试浪费GPU时间。

### Step 6: Export数据

```bash
bash scripts/export-cluster-data.sh
# 输出到 gs://blaze-ml-models/backups/YYYYMMDD-HHMM/
# 包含: postgres-dump.sql, grafana.db, prometheus-snapshot.tar.gz, neo4j-init-rls.cypher
```

### Step 7: 删除集群 (必须做)

```bash
# 先缩pod
kubectl scale deployment --all -n ml --replicas=0
kubectl scale deployment --all -n infra --replicas=0
sleep 30

# 删集群 — 这才是真正$0，只resize node pool不够
gcloud container clusters delete blaze-k8s \
    --zone=us-central1-a --project=advance-verve-475614-q4 --quiet

# 确认
gcloud container clusters list --project=advance-verve-475614-q4
# 应该看不到 blaze-k8s
```

**坑**: GKE Standard模式即使把节点池缩到0，系统pods（konnectivity-agent, fluentbit）也会触发NAP自动创建新节点。只有删整个cluster才能真正$0。

---

## Mac本地Dashboard

集群删除后，在Mac上恢复数据：

```bash
cd ~/Projects/HSM_LCR
./scripts/start-local-dashboards.sh
```

Dashboard URLs:
- MLflow: http://localhost:5001
- Grafana: http://localhost:3000 (admin/admin)
- Prometheus: http://localhost:9090
- Jaeger: http://localhost:16686
- Neo4j: http://localhost:7474 (neo4j/password)
- Langfuse: http://localhost:3001
- Airflow: http://localhost:8080 (admin/admin123)
- MinIO: http://localhost:9001 (minioadmin/minioadmin)
- Portainer: http://localhost:9002

**坑 - 端口冲突**:
- MLflow用5001:5000（5000被macOS AirPlay占）
- Portainer用9002:9000（9000被MinIO占）

停止: `docker compose -f docker-compose.mlops.yml down`

---

## 配额限制

| 资源 | 限额 | 用量 |
|---|---|---|
| T4 GPU (us-central1) | 1 | 1 (eval job) |
| SSD_TOTAL_GB (us-central1) | 500GB | ~200GB (用HDD绕过) |

---

## 常用诊断命令

```bash
# 查看所有pod状态
kubectl get pods -A

# GPU资源分配
kubectl describe node -l cloud.google.com/gke-nodepool=t4-gpu-spot | grep -A5 "Allocated resources"

# eval job日志
kubectl logs -n ml job/eval-hsm-lcr --tail=50

# 集群费用确认 ($0状态)
gcloud container clusters list --project=advance-verve-475614-q4
# 空 = $0

# GCS备份列表
gcloud storage ls gs://blaze-ml-models/backups/
```

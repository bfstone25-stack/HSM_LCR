# 增量索引报告 + Dashboard 取证指南
**生成: 2026-07-07 晨** · 主战场已迁 pop-os(增量) + Mac minikube(dashboards)

---

## Part 0 · 术语澄清 + 训练准则（重要）

**pubmed "增量" ≠ 模型训练。** 它是**知识库索引**：把 PubMed 摘要灌进 BM25/FTS5 检索库，
喂 RLS 的检索底座（论文 Text-RAG Stage-1），**不碰任何模型权重**。所以不存在"纯训 base model"的风险。

**真正做训练时的铁律**（我们这两天的血泪，exp001-006 纯 LM 弯路的教训）：
1. **必须对齐每篇论文的机理目标**，不是通用 LM 微调：
   HSM-LCR=层次注意力/记忆 · RLS=检索+符号验证 · BV-ToT=验证器搜索 · Social-MoE=路由专家 · Titans=记忆+工具。
2. **微调是有效的第二根杠杆，要用**：已验证「正确 LoRA(格式对齐 +6~23) ⊥ 机理臂(推理 +17~33)」两者**正交可叠加**，
   微调建立在机理基础上能拿到更好效果（completion-only 指令微调，非纯 LM）。
3. 一句话：**论文机理对齐的 LoRA 微调 + 机理臂，叠加**——既不退回纯训 base，也不放弃微调红利。

---

## Part 1 · PubMed 增量索引（夜间自动长大 · 属知识库非训练）

| 项 | 值 |
|---|---|
| 机制 | SQLite FTS5 + BM25 排序（论文 RLS Text-RAG 主通道，exp019 在 20k 上验证 MedQA +20） |
| 调度 | pop-os `systemd --user` 定时器 `pubmed-index.timer`，每晚 02:30，`Persistent=true`（错过补跑） |
| 当前进度 | **已索引 250,000 篇**（游标 shard 18/1295），库 `~/data/pubmed_fts.db` 338M |
| 速度 | 20万篇 ≈ 0.5 分钟（纯插入无嵌入，零 GPU）——瓶颈不在算力，节奏是刻意设的 |
| 一次灌满全量 | `PUBMED_BATCH=20000000 ~/pubmed_index_runner.sh`（~1900万篇，几十分钟） |

**查看进度**（pop-os 上）:
```bash
journalctl --user -u pubmed-index -f          # 实时日志
tail ~/pubmed_index.log                        # 历史
python3 rls/retrieval/pubmed_incremental.py --db ~/data/pubmed_fts.db \
    --query "metformin lactic acidosis" --k 3  # 试检索(即RLS Stage-1全语料版)
```

---

## Part 2 · 11 个 Dashboard 取证指南（Chrome 已开）

> 全部跑在 **Mac 本地 minikube**（GKE 已删，数据已恢复本地：MLflow 22实验、Langfuse 2320 trace）。
> 隧道自愈守护 `~/.dashboards/minikube-tunnels.sh` 已启，断线自动重连。

### 登录信息（你要求：尽量免登录，必须的才列）
**8 个免登录**（直接看）: Grafana `:3000`、MLflow `:5010`、Prometheus `:19090`、Jaeger `:16686`、Neo4j `:7474`(AUTH=none)、Jenkins `:8090`、Portainer 用免登录替代见下、Milvus `:9091`(gRPC无UI)


### 各盘数据实况（诚实标注）
| Dashboard | 数据状态 |
|---|---|
| MLflow | ✅ 22实验/94 run 全在 —— 实证核心 |
| Langfuse | ✅ 2320 traces —— 推理过程链路核心 |
| Grafana | ✅ 已恢复(时间窗已锁定实验期 07-04~07-07,打开即见曲线) |
| Prometheus | ✅ 61个指标已恢复(注意本地端口改为 **19090**,9090被Clash占用);查历史请把时间调到 07-05~07-06 |
| Jenkins | ✅ 5 job 全绿(在pop-os minikube :30809,Mac的:8090是本地minikube的jenkins) |
| Airflow | ✅ DAG定义在;历史run记录在postgres |
| Neo4j | ⚪ 空——GKE上EvoKG本来就未建(REPORT局限#2,论文future work),非丢失 |
| Jaeger | ⚪ 空——GKE的jaeger是内存型没备份;trace证据全在Langfuse |
| MinIO | ⚪ 近空——模型权重artifact未备份(太大);LoRA adapter在GCS gs://blaze-ml-models |
| Portainer/Milvus | 运维辅助,无实验数据 |

**3 个必须登录**（无法免密的，账密如下）:
| Dashboard | 用户名 | 密码 | 说明 |
|---|---|---|---|
| MinIO `:9001` | `minioadmin` | `minioadmin` | 对象存储控制台，天生要登录 |
| Airflow `:8080` | `admin` | `admin123` | 编排，FAB 强制登录 |
| Portainer `:9002` | `admin` | (bcrypt未知) | **改用免登录的 kubernetes-dashboard 看集群**，或看 Grafana |

### 五篇论文结论 → 去哪个盘看哪个证据

| 论文/结论 | Dashboard | 具体路径 |
|---|---|---|
| **全局总览** | Grafana `:3000` | [MLOps Overview](http://localhost:3000/d/mlops-overview/hsm-lcr-mlops-overview) — 训练 loss/eval 准确率/资源曲线 |
| **LoRA 增益**(格式对齐) | MLflow `:5010` | 实验 `lora-realdata-*`（5个项目）→ 看 final eval accuracy，对比 base |
| **机理增益**(推理+17~33) | MLflow `:5010` | 实验 `eval-mechanism-*`→ direct vs 机理臂 accuracy 差值 |
| **HSM-LCR 层次检索×1.91** | MLflow `:5010` | 实验 `eval-hierrag-hsm-lcr`→ 无/平铺/层次 三档 |
| **终评 n=100**(5项目) | MLflow `:5010` | 实验 `eval-accuracy-*`→ 每项目 base→final |
| **推理过程链路**(CoT/工具/检索) | Langfuse `:3001` | Traces(2320条)→ 按 project 过滤，看每步 prompt/输出/验证 |
| **调用时序/延迟** | Jaeger `:16686` | Service 选 hsm-lcr → 看 span 瀑布 |
| **模型/artifact 存储** | MinIO `:9001` | bucket `mlflow`→ LoRA adapter 权重、eval 产物 |
| **向量库(RLS 检索底座)** | Milvus `:9091` | gRPC 服务（HTTP 404 正常）；BM25 全语料在 pop-os FTS5 |
| **知识图谱(RLS EvoKG)** | Neo4j `:7474` | 免登录(AUTH=none)，看实体关系 |
| **编排调度** | Airflow `:8080` | DAG `general_mlops_pipeline`→ 训练→eval→注册 流水线 |
| **CI/CD** | Jenkins `:8090` | 5个 job（dev→smoke→promote main），5/5 SUCCESS |
| **集群总览** | Portainer `:9002` | minikube 全 pod/资源可视化 |

### 三条最有说服力的取证动线（建议按序看）
1. **"微调vs机理正交"**: MLflow → 并排开 `eval-accuracy-recurlm`(LoRA臂+20) 和 `eval-mechanism-recurlm`(工具臂+33)，两条独立杠杆。
2. **"检索价值在知识不在格式"**: MLflow `eval-mechanism-rls` 看 +20；Langfuse 过滤 rls 看检索到的真实 PubMed 摘要如何进 prompt。
3. **"GSM8K 平台是量尺伪影"**: 本地 `experiments_gke/exp026-gsm8k-clean.json`（2/26/84，官方82）对比旧 43.3；Grafana Overview 看 accuracy 曲线。

---

## Part 3 · GKE 实验数据已回传 Mac

25 个实验 JSON 全部在 **`~/Projects/HSM_LCR/experiments_gke/`**（含今晚补充 exp024/025/026）。
权威报告: `~/Projects/shared-infra/experiments/REPORT.md` + `SCORECARD.md` + `final_report.pdf`（5/5全绿终版）。

**重开 dashboards**（若隧道全断）: `~/.dashboards/minikube-tunnels.sh &` 然后刷新 Chrome。

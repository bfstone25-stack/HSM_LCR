#!/usr/bin/env bash
# open-dashboards.sh
# 打开GKE cluster上所有10个dashboard的port-forward并在浏览器打开
# 每次启动集群后运行一次即可

pkill -f "kubectl port-forward" 2>/dev/null || true
sleep 2

echo "启动所有port-forward..."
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

sleep 5

echo ""
echo "Dashboard URLs:"
echo "  http://localhost:5000   MLflow        (训练实验)"
echo "  http://localhost:3000   Grafana       (admin/admin)"
echo "  http://localhost:9090   Prometheus    (raw metrics)"
echo "  http://localhost:16686  Jaeger        (分布式追踪)"
echo "  http://localhost:8080   Airflow       (admin/admin123)"
echo "  http://localhost:8090   Jenkins       (CI/CD)"
echo "  http://localhost:7474   Neo4j Browser (neo4j/password)"
echo "  http://localhost:9001   MinIO         (minioadmin/minioadmin)"
echo "  http://localhost:9000   Portainer     (admin/admin)"
echo "  http://localhost:3001   Langfuse      (LLM observability)"
echo ""

open http://localhost:5000 &
open http://localhost:3000 &
open http://localhost:16686 &
open http://localhost:8080 &
open http://localhost:7474 &
open http://localhost:3001 &

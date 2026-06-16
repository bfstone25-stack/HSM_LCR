#!/usr/bin/env bash
# scripts/dev.sh — 一键启动 GCP VM + 所有服务 + 本地端口转发
#
# 用法:
#   bash scripts/dev.sh          # 启动 VM + 服务 + 端口转发（前台，Ctrl-C 停隧道）
#   bash scripts/dev.sh stop     # 停隧道 + 停 VM
#   bash scripts/dev.sh tunnel   # 仅开隧道（VM 已在运行时用）
#   bash scripts/dev.sh ssh      # 直接 SSH 进 VM

set -euo pipefail

# ── 配置 ──────────────────────────────────────────────────────────────────────
VM=blaze-dev-vm
ZONES=(us-central1-a us-central1-c us-east1-b)
SHARED_INFRA_DIR="\$HOME/shared-infra"
HSM_DIR="\$HOME/HSM_LCR"
PID_FILE=/tmp/hsm_tunnel.pid

# 所有需要转发的端口（shared-infra 统一服务 + 各项目 API）
FORWARD_PORTS=(
    # ── Shared infra ─────────────────────
    5000    # MLflow
    3000    # Grafana
    9090    # Prometheus
    16686   # Jaeger
    8080    # Airflow
    8090    # Jenkins
    7474    # Neo4j
    6379    # Redis
    9000    # MinIO API
    9001    # MinIO Console
    8010    # ChromaDB
    19530   # Milvus
    5050    # Docker Registry
    9443    # Portainer Docker UI
    # ── Project APIs ─────────────────────
    8000    # HSM-LCR API
    8002    # RecurLM API
    8003    # RecurLM metrics
    8020    # Social-MoE API
    8030    # RLS API
    8040    # BV-ToT gateway
)

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}▶${NC} $*"; }
warn() { echo -e "${YELLOW}⚠${NC}  $*"; }

# ── 工具函数 ──────────────────────────────────────────────────────────────────

find_vm_zone() {
    for z in "${ZONES[@]}"; do
        vm_st=$(gcloud compute instances describe "$VM" --zone="$z" \
                    --format='value(status)' 2>/dev/null || true)
        if [[ -n "$vm_st" ]]; then echo "$z:$vm_st"; return; fi
    done
    echo ""
}

start_vm() {
    local info
    info=$(find_vm_zone)
    [[ -z "$info" ]] && { warn "VM '$VM' not found in any zone"; exit 1; }

    ZONE="${info%%:*}"
    local st="${info##*:}"

    if [[ "$st" == "RUNNING" ]]; then
        log "VM already running in $ZONE"
    else
        log "Starting VM in $ZONE (was $st)..."
        gcloud compute instances start "$VM" --zone="$ZONE" --quiet
        log "VM started"
    fi

    log "Waiting for SSH..."
    for i in $(seq 1 12); do
        gcloud compute ssh "$VM" --zone="$ZONE" --command="true" \
            --ssh-flag="-o ConnectTimeout=5 -o StrictHostKeyChecking=no" \
            2>/dev/null && break
        sleep 5
    done

    VM_IP=$(gcloud compute instances describe "$VM" --zone="$ZONE" \
                --format='get(networkInterfaces[0].accessConfigs[0].natIP)')
    log "VM IP: $VM_IP  zone: $ZONE"
    export ZONE VM_IP
}

run_on_vm() {
    gcloud compute ssh "$VM" --zone="$ZONE" \
        --ssh-flag="-o StrictHostKeyChecking=no" \
        --command="$1" 2>&1
}

build_L_flags() {
    local flags=""
    for p in "${FORWARD_PORTS[@]}"; do flags+="-L ${p}:localhost:${p} "; done
    echo "$flags"
}

open_tunnel() {
    log "Opening port-forward tunnel..."
    # shellcheck disable=SC2046
    gcloud compute ssh "$VM" --zone="$ZONE" \
        --ssh-flag="$(build_L_flags) -N -o ServerAliveInterval=30 -o StrictHostKeyChecking=no" \
        -- -N &
    echo $! > "$PID_FILE"

    echo ""
    echo "  ┌──────────────────────────────────────────────────┐"
    echo "  │  Shared dashboards (one instance per service)    │"
    echo "  │                                                  │"
    echo "  │  MLflow      →  http://localhost:5000            │"
    echo "  │  Grafana     →  http://localhost:3000            │"
    echo "  │  Jaeger      →  http://localhost:16686           │"
    echo "  │  Airflow     →  http://localhost:8080            │"
    echo "  │  Jenkins     →  http://localhost:8090            │"
    echo "  │  Neo4j       →  http://localhost:7474            │"
    echo "  │  MinIO       →  http://localhost:9001            │"
    echo "  │  ChromaDB    →  http://localhost:8010            │"
    echo "  │  Prometheus  →  http://localhost:9090            │"
    echo "  │                                                  │"
    echo "  │  Project APIs                                    │"
    echo "  │  HSM-LCR     →  http://localhost:8000/docs      │"
    echo "  │  RecurLM     →  http://localhost:8000            │"
    echo "  │  RLS         →  http://localhost:8030            │"
    echo "  │  Social-MoE  →  http://localhost:8020            │"
    echo "  └──────────────────────────────────────────────────┘"
    echo ""

    # 自动在 Mac 打开所有 dashboards
    open "http://localhost:5000"        # MLflow (all projects)
    open "http://localhost:3000"        # Grafana (all projects)
    open "http://localhost:16686"       # Jaeger  (all projects)
    open "http://localhost:8080"        # Airflow (all DAGs)
    open "http://localhost:8090"        # Jenkins (all pipelines)
    open "http://localhost:7474"        # Neo4j
    open "http://localhost:9001"        # MinIO console
    open "https://localhost:9443"       # Portainer Docker UI
    open "http://localhost:9090"        # Prometheus

    log "Tunnel running (PID $(cat $PID_FILE)). Ctrl-C or 'bash scripts/dev.sh stop' to quit."
}

stop_tunnel() {
    if [[ -f "$PID_FILE" ]]; then
        kill "$(cat $PID_FILE)" 2>/dev/null && log "Tunnel stopped" || true
        rm -f "$PID_FILE"
    fi
}

# ── 命令入口 ──────────────────────────────────────────────────────────────────

case "${1:-up}" in

    up)
        start_vm

        log "Syncing repos on VM..."
        run_on_vm "
            # shared-infra: clone if missing, else pull
            if [ ! -d $SHARED_INFRA_DIR ]; then
                git clone git@github.com:bfstone25-stack/shared-infra.git $SHARED_INFRA_DIR
            else
                git -C $SHARED_INFRA_DIR pull --quiet
            fi

            # HSM-LCR: pull latest
            git -C $HSM_DIR pull --quiet
        "

        log "Starting shared-infra services..."
        run_on_vm "
            cd $SHARED_INFRA_DIR
            [ ! -f .env ] && cp .env.example .env
            docker compose up -d
        "

        log "Starting HSM-LCR services + API..."
        run_on_vm "bash $HSM_DIR/scripts/vm_start_services.sh"

        open_tunnel
        trap 'stop_tunnel; log "Tunnel closed."' INT TERM
        wait "$(cat $PID_FILE)" 2>/dev/null || true
        ;;

    tunnel)
        info=$(find_vm_zone)
        ZONE="${info%%:*}"
        open_tunnel
        trap 'stop_tunnel' INT TERM
        wait "$(cat $PID_FILE)" 2>/dev/null || true
        ;;

    ssh)
        info=$(find_vm_zone)
        ZONE="${info%%:*}"
        exec gcloud compute ssh "$VM" --zone="$ZONE" \
            --ssh-flag="-o StrictHostKeyChecking=no"
        ;;

    stop)
        stop_tunnel
        info=$(find_vm_zone)
        if [[ -n "$info" && "${info##*:}" == "RUNNING" ]]; then
            ZONE="${info%%:*}"
            log "Stopping VM $VM in $ZONE..."
            gcloud compute instances stop "$VM" --zone="$ZONE" --quiet
            log "VM stopped"
        else
            log "VM not running"
        fi
        ;;

    *)
        echo "Usage: bash scripts/dev.sh [up|stop|tunnel|ssh]"
        exit 1
        ;;
esac

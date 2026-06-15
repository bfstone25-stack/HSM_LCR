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
ZONES=(us-central1-a us-central1-c us-east1-b)   # 按顺序尝试，首选区优先
PROJECT_DIR_VM="\$HOME/HSM_LCR"
PID_FILE=/tmp/hsm_tunnel.pid

# 本地端口 → VM 端口（两边相同）
FORWARD_PORTS=(8010 5002 3001 7474 16687 9090)

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}▶${NC} $*"; }
warn() { echo -e "${YELLOW}⚠${NC}  $*"; }

# ── 工具函数 ──────────────────────────────────────────────────────────────────

find_vm_zone() {
    # 返回 VM 所在且处于 RUNNING 或 TERMINATED 状态的区
    for z in "${ZONES[@]}"; do
        status=$(gcloud compute instances describe "$VM" --zone="$z" \
                     --format='value(status)' 2>/dev/null || true)
        if [[ -n "$status" ]]; then
            echo "$z:$status"
            return
        fi
    done
    echo ""
}

start_vm() {
    local info
    info=$(find_vm_zone)
    [[ -z "$info" ]] && { warn "VM '$VM' not found in any zone"; exit 1; }

    ZONE="${info%%:*}"
    local status="${info##*:}"

    if [[ "$status" == "RUNNING" ]]; then
        log "VM already running in $ZONE"
    else
        log "Starting VM in $ZONE (was $status)..."
        gcloud compute instances start "$VM" --zone="$ZONE" --quiet
        log "VM started"
    fi

    # 等 SSH 就绪（最多 60 s）
    log "Waiting for SSH..."
    for i in $(seq 1 12); do
        gcloud compute ssh "$VM" --zone="$ZONE" --command="true" \
            --ssh-flag="-o ConnectTimeout=5 -o StrictHostKeyChecking=no" \
            2>/dev/null && break
        sleep 5
    done

    # 获取当前外部 IP（动态 IP 每次开机可能变）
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
    echo "  ┌─────────────────────────────────────────────┐"
    echo "  │  Boards (open in Mac browser)               │"
    echo "  │  HSM-LCR API  →  http://localhost:8010      │"
    echo "  │  MLflow       →  http://localhost:5002      │"
    echo "  │  Grafana      →  http://localhost:3001      │"
    echo "  │  Neo4j        →  http://localhost:7474      │"
    echo "  │  Jaeger       →  http://localhost:16687     │"
    echo "  │  Prometheus   →  http://localhost:9090      │"
    echo "  └─────────────────────────────────────────────┘"
    echo ""

    # 自动在 Mac 打开所有项目的 dashboards（重复端口只开一次）
    # ── HSM-LCR ──────────────────────────────────────
    open "http://localhost:8010/docs"   # HSM-LCR API
    open "http://localhost:5002"        # HSM-LCR MLflow
    open "http://localhost:3001"        # HSM-LCR Grafana
    open "http://localhost:7474"        # HSM-LCR Neo4j
    open "http://localhost:16687"       # HSM-LCR Jaeger
    open "http://localhost:8080"        # HSM-LCR Jenkins / RecurLM Airflow
    # ── RecurLM ──────────────────────────────────────
    open "http://localhost:8000"        # RecurLM API
    open "http://localhost:8090"        # RecurLM Jenkins
    open "http://localhost:5001"        # RecurLM / RLS MLflow
    open "http://localhost:3000"        # RecurLM / RLS / BV-ToT / Social-MoE Grafana
    open "http://localhost:16686"       # RecurLM / Social-MoE Jaeger
    open "http://localhost:5050"        # RecurLM Docker Registry UI
    # ── RLS ──────────────────────────────────────────
    open "http://localhost:7475"        # RLS Neo4j
    open "http://localhost:8001"        # RLS ChromaDB
    # ── BV-ToT ───────────────────────────────────────
    open "http://localhost:9001"        # MinIO Console (BV-ToT / RecurLM / Social-MoE)
    open "http://localhost:5000"        # BV-ToT MLflow
    # ── Shared ───────────────────────────────────────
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

        log "Starting Docker services + API on VM..."
        run_on_vm "bash $PROJECT_DIR_VM/scripts/vm_start_services.sh"

        open_tunnel
        # 前台等待隧道（Ctrl-C 退出）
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

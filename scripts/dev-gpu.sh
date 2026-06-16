#!/usr/bin/env bash
# scripts/dev-gpu.sh — 一键建立 T4 Spot GPU VM，跑通5个项目，用完关闭删除
#
# 用法:
#   bash scripts/dev-gpu.sh up      # 建VM + 启动所有服务 + 开tunnel
#   bash scripts/dev-gpu.sh stop    # 关tunnel + 停VM（保留VM，不删）
#   bash scripts/dev-gpu.sh down    # 关tunnel + 停VM + 删VM（彻底销毁）
#   bash scripts/dev-gpu.sh tunnel  # 仅开tunnel（VM已在运行时用）
#   bash scripts/dev-gpu.sh ssh     # 直接SSH进VM

set -euo pipefail

# ── 配置 ──────────────────────────────────────────────────────────────────────
VM=blaze-gpu-vm
ZONE=""  # auto-probed below
MACHINE_TYPE=n1-standard-4      # T4: 4 CPU, 15GB RAM, ~$0.11/hr Spot
DISK_SIZE=200GB
PROJECT=$(gcloud config get-value project)

SHARED_INFRA_DIR="\$HOME/shared-infra"
HSM_DIR="\$HOME/HSM_LCR"
PID_FILE=/tmp/gpu_tunnel.pid
LOCAL_PROJECTS_DIR="$HOME/Projects"  # Mac-side project root for rsync

# TinyLlama 先测流程，上GPU后改成正式模型只需改这里
BACKBONE_MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
BVTOT_MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
SOCIAL_MOE_MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# 转正式模型时取消注释：
# BACKBONE_MODEL="deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
# BVTOT_MODEL="llava-hf/llava-1.5-7b-hf"
# SOCIAL_MOE_MODEL="codellama/CodeLlama-7b-hf"

FORWARD_PORTS=(
    5000 3000 9090 16686 8080 8090
    7474 6379 9000 9001 8010 19530
    5050 9443
    8000 8001 8020 8030 8040
)

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}▶${NC} $*"; }
warn() { echo -e "${YELLOW}⚠${NC}  $*"; }

# ── 探测可用Zone ──────────────────────────────────────────────────────────────
probe_zone() {
    local candidates=(
        us-central1-a us-central1-b us-central1-c us-central1-f
        us-east1-b us-east1-c
        us-west4-a us-west4-b
        europe-west4-a europe-west4-b
        asia-southeast1-a asia-southeast1-b
    )
    log "Auto-probing zones for T4 Spot availability..."
    for z in "${candidates[@]}"; do
        if gcloud compute instances create "probe-l4-$$" \
            --zone="$z" \
            --machine-type="$MACHINE_TYPE" \
            --accelerator="type=nvidia-tesla-t4,count=1" \
            --maintenance-policy=TERMINATE \
            --provisioning-model=SPOT \
            --instance-termination-action=STOP \
            --boot-disk-size=10GB \
            --image-family=ubuntu-2204-lts \
            --image-project=ubuntu-os-cloud \
            --quiet 2>/dev/null; then
            gcloud compute instances delete "probe-t4-$$" --zone="$z" --quiet 2>/dev/null || true
            log "Zone with T4 Spot capacity: $z"
            ZONE="$z"
            return 0
        fi
    done
    echo "ERROR: No T4 Spot capacity found in any zone. Try later."
    exit 1
}

# ── 创建 VM ───────────────────────────────────────────────────────────────────
create_vm() {
    # Find an existing VM in any zone if ZONE not set
    if [[ -z "$ZONE" ]]; then
        existing=$(gcloud compute instances list --filter="name=$VM" \
            --format='value(zone)' 2>/dev/null | head -1)
        if [[ -n "$existing" ]]; then
            ZONE="$existing"
            log "Found existing VM in zone: $ZONE"
        else
            probe_zone
        fi
    fi

    if gcloud compute instances describe "$VM" --zone="$ZONE" &>/dev/null; then
        local status
        status=$(gcloud compute instances describe "$VM" --zone="$ZONE" --format='value(status)')
        if [[ "$status" == "TERMINATED" ]]; then
            log "VM exists but is TERMINATED. Starting it..."
            gcloud compute instances start "$VM" --zone="$ZONE" --quiet
            sleep 15
        else
            log "VM $VM already exists and is $status"
            return
        fi
    else
        # Check for existing snapshot to restore from
        LATEST_SNAP=$(gcloud compute snapshots list \
            --filter="name~'^blaze-gpu-snap'" \
            --sort-by='~creationTimestamp' \
            --format='value(name)' 2>/dev/null | head -1)

        if [[ -n "$LATEST_SNAP" ]]; then
            log "Found snapshot: $LATEST_SNAP — restoring (skips ~30min venv install)..."
            gcloud compute instances create "$VM" \
                --zone="$ZONE" \
                --machine-type="$MACHINE_TYPE" \
                --accelerator="type=nvidia-tesla-t4,count=1" \
                --maintenance-policy=TERMINATE \
                --provisioning-model=SPOT \
                --instance-termination-action=STOP \
                --boot-disk-size="$DISK_SIZE" \
                --boot-disk-type=pd-ssd \
                --source-snapshot="$LATEST_SNAP" \
                --scopes=cloud-platform \
                --quiet
        else
            log "No snapshot — creating fresh VM: $VM ($MACHINE_TYPE, $ZONE)..."
            gcloud compute instances create "$VM" \
                --zone="$ZONE" \
                --machine-type="$MACHINE_TYPE" \
                --accelerator="type=nvidia-tesla-t4,count=1" \
                --maintenance-policy=TERMINATE \
                --provisioning-model=SPOT \
                --instance-termination-action=STOP \
                --boot-disk-size="$DISK_SIZE" \
                --boot-disk-type=pd-ssd \
                --image-family=ubuntu-2204-lts \
                --image-project=ubuntu-os-cloud \
                --metadata="install-nvidia-driver=true" \
                --scopes=cloud-platform \
                --quiet
        fi

    log "VM created. Waiting for SSH..."
    sleep 30
    for i in $(seq 1 20); do
        gcloud compute ssh "$VM" --zone="$ZONE" \
            --command="true" \
            --ssh-flag="-o ConnectTimeout=5 -o StrictHostKeyChecking=no" \
            2>/dev/null && break
        sleep 10
    done

        log "Installing NVIDIA drivers + Docker + Python..."
        run_on_vm "
            # NVIDIA driver
            sudo apt-get update -qq
            sudo apt-get install -y -qq \
                linux-headers-\$(uname -r) \
                nvidia-driver-535 \
                nvidia-cuda-toolkit

            # Docker
            curl -fsSL https://get.docker.com | sudo sh
            sudo usermod -aG docker \$USER
            sudo systemctl enable --now docker

            # NVIDIA Container Toolkit
            distribution=\$(. /etc/os-release; echo \$ID\$VERSION_ID)
            curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
                | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
            curl -fsSL https://nvidia.github.io/libnvidia-container/\$distribution/libnvidia-container.list \
                | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
                | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
            sudo apt-get update -qq
            sudo apt-get install -y -qq nvidia-container-toolkit
            sudo nvidia-ctk runtime configure --runtime=docker
            sudo systemctl restart docker

            # Python 3.12
            sudo add-apt-repository -y ppa:deadsnakes/ppa
            sudo apt-get install -y -qq python3.12 python3.12-venv

            # SSH key for GitHub
            test -f ~/.ssh/id_ed25519 || ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ''
            echo '--- Add this SSH key to GitHub if not already added ---'
            cat ~/.ssh/id_ed25519.pub

            # Reboot without releasing the Spot slot
            sudo reboot
        " || true  # reboot disconnects SSH, ignore exit code

        log "Waiting for VM to come back after reboot (driver activation)..."
        sleep 60
        for i in $(seq 1 24); do
            gcloud compute ssh "$VM" --zone="$ZONE" \
                --command="nvidia-smi -L" \
                --ssh-flag="-o ConnectTimeout=10 -o StrictHostKeyChecking=no" \
                2>/dev/null && break
            sleep 10
        done
        log "GPU VM ready"
    fi
}

# ── 工具函数 ──────────────────────────────────────────────────────────────────
run_on_vm() {
    gcloud compute ssh "$VM" --zone="$ZONE" \
        --ssh-flag="-o StrictHostKeyChecking=no" \
        --command="$1" 2>&1
}

build_L_flags() {
    local flags=""
    for p in "${FORWARD_PORTS[@]}"; do
        flags+="-L ${p}:localhost:${p} "
    done
    echo "$flags"
}

open_tunnel() {
    log "Opening port-forward tunnel..."
    gcloud compute ssh "$VM" --zone="$ZONE" \
        --ssh-flag="$(build_L_flags) -N \
            -o ServerAliveInterval=30 \
            -o StrictHostKeyChecking=no" \
        -- -N &
    echo $! > "$PID_FILE"

    echo ""
    echo "  ┌──────────────────────────────────────────────────┐"
    echo "  │  GPU VM dashboards (T4 Spot, real inference)     │"
    echo "  │                                                  │"
    echo "  │  MLflow      →  http://localhost:5000            │"
    echo "  │  Grafana     →  http://localhost:3000            │"
    echo "  │  Jaeger      →  http://localhost:16686           │"
    echo "  │  Airflow     →  http://localhost:8080            │"
    echo "  │  Jenkins     →  http://localhost:8090            │"
    echo "  │  Neo4j       →  http://localhost:7474            │"
    echo "  │  MinIO       →  http://localhost:9001            │"
    echo "  │  Prometheus  →  http://localhost:9090            │"
    echo "  │  Portainer   →  https://localhost:9443           │"
    echo "  │                                                  │"
    echo "  │  Project APIs (GPU)                              │"
    echo "  │  HSM-LCR     →  http://localhost:8000/docs       │"
    echo "  │  RecurLM     →  http://localhost:8001            │"
    echo "  │  RLS         →  http://localhost:8030            │"
    echo "  │  Social-MoE  →  http://localhost:8020            │"
    echo "  │  BV-ToT      →  http://localhost:8040            │"
    echo "  └──────────────────────────────────────────────────┘"
    echo ""

    open "http://localhost:5000"
    open "http://localhost:3000"
    open "http://localhost:16686"
    open "http://localhost:8080"
    open "http://localhost:8090"
    open "http://localhost:7474"
    open "http://localhost:9001"
    open "https://localhost:9443"
    open "http://localhost:9090"
}

stop_tunnel() {
    if [[ -f "$PID_FILE" ]]; then
        kill "$(cat $PID_FILE)" 2>/dev/null && log "Tunnel stopped" || true
        rm -f "$PID_FILE"
    fi
}

# ── rsync本地代码到VM ─────────────────────────────────────────────────────────
sync_repos() {
    local vm_ip
    vm_ip=$(gcloud compute instances describe "$VM" --zone="$ZONE" \
        --format='value(networkInterfaces[0].accessConfigs[0].natIP)')
    local ssh_key="$HOME/.ssh/google_compute_engine"
    local ssh_opt="-o StrictHostKeyChecking=no -o ConnectTimeout=10"
    local user="$USER"

    log "Rsyncing project repos to GPU VM ($vm_ip)..."
    for repo in shared-infra HSM_LCR RecurLM RLS Social_MoE BV-ToT; do
        local local_path="$LOCAL_PROJECTS_DIR/$repo"
        [[ -d "$local_path" ]] || { warn "Missing local dir: $local_path — skipping"; continue; }
        log "  → $repo"
        rsync -az --delete \
            --exclude='.venv' --exclude='__pycache__' \
            --exclude='*.pyc' --exclude='.git' \
            --exclude='*.egg-info' \
            -e "ssh -i $ssh_key $ssh_opt" \
            "$local_path/" \
            "$user@$vm_ip:~/$repo/" 2>&1
    done
    log "Repos synced"
}

# ── 启动所有服务 ──────────────────────────────────────────────────────────────
start_services() {
    sync_repos

    log "Starting shared-infra..."
    run_on_vm "
        cd ~/shared-infra
        [ ! -f .env ] && cp .env.example .env
        docker compose up -d
    "

    log "Waiting for shared-infra to be healthy..."
    run_on_vm "
        for i in \$(seq 1 18); do
            curl -sf http://localhost:5000/health > /dev/null 2>&1 && echo 'MLflow ready' && break
            sleep 5
        done
    "

    log "Starting GPU project APIs..."
    gcloud compute scp \
        "$LOCAL_PROJECTS_DIR/HSM_LCR/scripts/vm_start_services_gpu.sh" \
        "$VM:/tmp/vm_start_services_gpu.sh" \
        --zone="$ZONE" 2>&1

    run_on_vm "
        BACKBONE_MODEL=$BACKBONE_MODEL \
        BVTOT_MODEL=$BVTOT_MODEL \
        SOCIAL_MOE_MODEL=$SOCIAL_MOE_MODEL \
        bash /tmp/vm_start_services_gpu.sh
    "
}

# ── 命令入口 ──────────────────────────────────────────────────────────────────
case "${1:-up}" in

    up)
        create_vm
        start_services
        open_tunnel
        trap 'stop_tunnel; log "Tunnel closed."' INT TERM
        wait "$(cat $PID_FILE)" 2>/dev/null || true
        ;;

    tunnel)
        open_tunnel
        trap 'stop_tunnel' INT TERM
        wait "$(cat $PID_FILE)" 2>/dev/null || true
        ;;

    ssh)
        exec gcloud compute ssh "$VM" --zone="$ZONE" \
            --ssh-flag="-o StrictHostKeyChecking=no"
        ;;

    stop)
        stop_tunnel
        if gcloud compute instances describe "$VM" --zone="$ZONE" \
                --format='value(status)' 2>/dev/null | grep -q RUNNING; then
            log "Stopping VM $VM..."
            gcloud compute instances stop "$VM" --zone="$ZONE" --quiet
            log "VM stopped (preserved, not deleted)"
        fi
        ;;

    down)
        stop_tunnel
        # Find zone if not set
        if [[ -z "$ZONE" ]]; then
            ZONE=$(gcloud compute instances list --filter="name=$VM" \
                --format='value(zone)' 2>/dev/null | head -1)
        fi
        if [[ -n "$ZONE" ]]; then
            SNAP_NAME="blaze-gpu-snap-$(date +%Y%m%d-%H%M)"
            log "Taking disk snapshot: $SNAP_NAME (~2.6/month, saves today's venvs)..."
            gcloud compute disks snapshot "$VM" \
                --zone="$ZONE" \
                --snapshot-names="$SNAP_NAME" \
                --quiet 2>&1
            log "Snapshot saved: $SNAP_NAME"
            # Keep only the 2 most recent snapshots to save cost
            old_snaps=$(gcloud compute snapshots list \
                --filter="name~'^blaze-gpu-snap'" \
                --sort-by='~creationTimestamp' \
                --format='value(name)' | tail -n +3)
            for s in $old_snaps; do
                log "Removing old snapshot: $s"
                gcloud compute snapshots delete "$s" --quiet 2>/dev/null || true
            done
        fi
        log "Deleting GPU VM $VM..."
        gcloud compute instances delete "$VM" \
            --zone="$ZONE" \
            --quiet \
            2>/dev/null || log "VM already deleted"
        log "Done — disk+compute charges stopped. Snapshot costs ~\$2.6/month."
        ;;

    *)
        echo "Usage: bash scripts/dev-gpu.sh [up|stop|down|tunnel|ssh]"
        exit 1
        ;;
esac

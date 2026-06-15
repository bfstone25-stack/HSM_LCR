#!/usr/bin/env bash
# scripts/vm_start_services.sh — restart all docker services on VM boot
#
# Install as a systemd one-shot (run once after boot):
#   sudo cp scripts/vm_start_services.sh /usr/local/bin/hsm_start_services.sh
#   sudo chmod +x /usr/local/bin/hsm_start_services.sh
#   sudo cp infra/systemd/hsm-services.service /etc/systemd/system/
#   sudo systemctl enable hsm-services
#
# Or just run manually after SSH in:
#   bash ~/HSM_LCR/scripts/vm_start_services.sh

set -euo pipefail

PROJECT_DIR="$HOME/HSM_LCR"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

log "Starting all docker services..."
cd "$PROJECT_DIR"
docker compose up -d

log "Waiting for Milvus..."
for i in $(seq 1 30); do
    curl -sf http://localhost:9091/healthz &>/dev/null && log "Milvus ready" && break
    sleep 5
done

log "Starting HSM-LCR API on :8010..."
source .venv/bin/activate
pkill -f 'uvicorn serving.api' 2>/dev/null || true
nohup uvicorn serving.api:app --host 0.0.0.0 --port 8010 > /tmp/hsm_api.log 2>&1 &
echo $! > /tmp/hsm_api.pid

log "All services up. API log: tail -f /tmp/hsm_api.log"

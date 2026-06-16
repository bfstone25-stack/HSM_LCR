#!/usr/bin/env bash
# scripts/vm_start_services.sh — start all 5 project APIs on the VM
# Called by scripts/dev.sh automatically; can also run manually.

set -euo pipefail

HSM_DIR="$HOME/HSM_LCR"
DAEMON_CFG="$HSM_DIR/infra/docker/daemon.json"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

start_api() {
    # usage: start_api <name> <dir> <module> <port> <log> [extra_env=VAL ...]
    local name=$1 dir=$2 module=$3 port=$4 log=$5
    shift 5
    pkill -f "uvicorn $module" 2>/dev/null || true
    cd "$dir"
    env "$@" nohup .venv/bin/python -m uvicorn "$module" --host 0.0.0.0 --port "$port" \
        > "$log" 2>&1 &
    echo $! > "/tmp/${name}.pid"
    log "Started $name on :$port (log: $log)"
}

# ── 1. Docker daemon GC config (first run only) ──────────────────────────
if ! diff -q "$DAEMON_CFG" /etc/docker/daemon.json &>/dev/null; then
    log "Updating Docker daemon config (build-cache GC ≤ 5 GB)..."
    sudo cp "$DAEMON_CFG" /etc/docker/daemon.json
    sudo systemctl reload docker 2>/dev/null || sudo kill -HUP "$(pidof dockerd)"
    log "Docker daemon reloaded"
fi

# ── 2. HSM-LCR local docker services (etcd + milvus) ────────────────────
log "Starting HSM-LCR Docker services..."
cd "$HSM_DIR"
docker compose up -d

log "Waiting for Milvus..."
for i in $(seq 1 18); do
    curl -sf http://localhost:9091/healthz &>/dev/null && log "Milvus ready (${i}×5 s)" && break
    [[ $i -eq 18 ]] && { log "Milvus timeout — check: docker logs hsm-milvus"; exit 1; }
    sleep 5
done

# ── 3. All 5 project APIs ────────────────────────────────────────────────
start_api hsm    "$HOME/HSM_LCR"    "serving.api:app"    8000 /tmp/hsm_api.log
start_api recurlm "$HOME/RecurLM"   "app.main:app"       8002 /tmp/recurlm_api.log \
    RAY_ADDRESS=local \
    METRICS_PORT=8003
start_api rls    "$HOME/RLS"        "app.main:app"       8030 /tmp/rls_api.log
start_api socialmoe "$HOME/Social_MoE" "main:app" 8020 /tmp/socialmoe_api.log \
    RAY_ADDRESS=local \
    MLFLOW_TRACKING_URI=http://localhost:5000 \
    REDIS_URL=redis://localhost:6379/4
start_api bvtot  "$HOME/BV-ToT"    "gateway.main:app"   8040 /tmp/bvtot_api.log \
    MLFLOW_TRACKING_URI=http://localhost:5000 \
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 \
    REDIS_URL=redis://localhost:6379/3 \
    NEO4J_URI=bolt://localhost:7687 \
    GPU_WORKER_TARGET=localhost:50051

# ── 4. Wait briefly and report status ────────────────────────────────────
sleep 6
log "=== API status ==="
for entry in "HSM-LCR:8000" "RecurLM:8001" "RLS:8030" "Social-MoE:8020" "BV-ToT:8040"; do
    name="${entry%%:*}" port="${entry##*:}"
    if ss -tlnp 2>/dev/null | grep -q ":$port " || curl -sf "http://localhost:$port/" &>/dev/null; then
        log "  ✓ $name :$port"
    else
        log "  ✗ $name :$port — check /tmp/${name,,}_api.log"
    fi
done

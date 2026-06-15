#!/usr/bin/env bash
# scripts/vm_start_services.sh — restart all docker services on VM boot
# Called by scripts/dev.sh automatically; can also run manually.

set -euo pipefail

PROJECT_DIR="$HOME/HSM_LCR"
DAEMON_CFG="$PROJECT_DIR/infra/docker/daemon.json"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

cd "$PROJECT_DIR"

# ── 1. 首次安装时配置 Docker daemon（build cache 自动 GC 上限 5 GB）────────
# 镜像 layer 缓存不动（下次 docker compose up 仍然秒级），只限制 build cache。
if ! diff -q "$DAEMON_CFG" /etc/docker/daemon.json &>/dev/null; then
    log "Updating Docker daemon config (build-cache GC ≤ 5 GB)..."
    sudo cp "$DAEMON_CFG" /etc/docker/daemon.json
    sudo systemctl reload docker 2>/dev/null || sudo kill -HUP "$(pidof dockerd)"
    log "Docker daemon reloaded"
fi

# ── 2. 启动所有 compose 服务（镜像已缓存，通常 < 10 s）───────────────────
log "Starting Docker services..."
docker compose up -d

# ── 3. 等 Milvus 健康（最多 90 s）───────────────────────────────────────
log "Waiting for Milvus..."
for i in $(seq 1 18); do
    curl -sf http://localhost:9091/healthz &>/dev/null && log "Milvus ready (${i}×5 s)" && break
    [[ $i -eq 18 ]] && { log "Milvus timeout — check: docker logs hsm-milvus"; exit 1; }
    sleep 5
done

# ── 4. 启动 HSM-LCR API ──────────────────────────────────────────────────
log "Starting HSM-LCR API on :8010..."
source .venv/bin/activate
pkill -f 'uvicorn serving.api' 2>/dev/null || true
nohup uvicorn serving.api:app --host 0.0.0.0 --port 8010 \
    > /tmp/hsm_api.log 2>&1 &
echo $! > /tmp/hsm_api.pid

log "Done — all services up in ~$(date '+%S') s"
log "API log: tail -f /tmp/hsm_api.log"

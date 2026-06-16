#!/usr/bin/env bash
# scripts/vm_start_services_gpu.sh — GPU VM上启动所有5个项目API
# 由 dev-gpu.sh 调用，也可手动执行

set -euo pipefail

BACKBONE_MODEL="${BACKBONE_MODEL:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"
BVTOT_MODEL="${BVTOT_MODEL:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"
SOCIAL_MOE_MODEL="${SOCIAL_MOE_MODEL:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

TORCH_GPU="torch --index-url https://download.pytorch.org/whl/cu121"

setup_venv() {
    local name=$1 dir=$2
    shift 2
    # extra install commands passed as args (e.g. for torch override)
    if [[ -f "$dir/.venv/bin/uvicorn" ]]; then
        log "  $name: venv OK (skipping)"
        return
    fi
    log "  $name: creating venv + installing deps..."
    cd "$dir"
    python3.12 -m venv .venv
    .venv/bin/pip install --quiet --upgrade pip setuptools wheel

    # install torch with CUDA first (overrides CPU-only torch in requirements)
    .venv/bin/pip install --quiet $TORCH_GPU transformers accelerate

    # install project requirements (ignore errors from optional extras)
    if [[ -f requirements.txt ]]; then
        .venv/bin/pip install --quiet -r requirements.txt 2>&1 \
            | grep -v "^Collecting\|^Downloading\|^Installing\|^Using\|already satisfied" || true
    fi

    # run any extra setup commands passed in
    for cmd in "$@"; do
        eval "$cmd" || true
    done
    log "  $name: done"
}

patch_pydantic() {
    local site_pkg
    site_pkg=$("$1/.venv/bin/python" -c "import site; print(site.getsitepackages()[0])" 2>/dev/null)
    local target="$site_pkg/pydantic/v1/typing.py"
    if [[ -f "$target" ]] && grep -q "_evaluate(globalns, localns)" "$target"; then
        sed -i 's/_evaluate(globalns, localns)/_evaluate(globalns, localns, frozenset(), recursive_guard=frozenset())/g' "$target"
        log "  pydantic v1 patch applied in $1"
    fi
}

setup_all_venvs() {
    log "Setting up project venvs (first run ~10-20 min, subsequent runs instant)..."

    setup_venv hsm    "$HOME/HSM_LCR"
    setup_venv recurlm "$HOME/RecurLM"
    setup_venv rls    "$HOME/RLS"

    # Social-MoE: airflow conflicts with torch, install separately
    if [[ ! -f "$HOME/Social_MoE/.venv/bin/uvicorn" ]]; then
        log "  socialmoe: creating venv + installing deps..."
        cd "$HOME/Social_MoE"
        python3.12 -m venv .venv
        .venv/bin/pip install --quiet --upgrade pip setuptools wheel
        .venv/bin/pip install --quiet $TORCH_GPU transformers accelerate
        .venv/bin/pip install --quiet -r requirements.txt \
            --ignore-requires-python 2>&1 \
            | grep -v "^Collecting\|^Downloading\|^Installing\|^Using\|already satisfied" || true
        log "  socialmoe: done"
    else
        log "  socialmoe: venv OK (skipping)"
    fi

    setup_venv bvtot  "$HOME/BV-ToT" \
        ".venv/bin/pip install --quiet grpcio grpcio-tools 2>&1 | grep -v '^Collecting\|^Down'"

    # Apply pydantic v1 patch to projects that need it
    for proj in BV-ToT Social_MoE; do
        patch_pydantic "$HOME/$proj"
    done

    log "All venvs ready"
}

start_api() {
    local name=$1 dir=$2 module=$3 port=$4 logfile=$5
    shift 5
    pkill -f "uvicorn $module" 2>/dev/null || true
    cd "$dir"
    env "$@" nohup .venv/bin/python -m uvicorn "$module" \
        --host 0.0.0.0 \
        --port "$port" \
        > "$logfile" 2>&1 &
    echo $! > "/tmp/${name}.pid"
    log "Started $name on :$port"
}

# ── 验证GPU可用 ───────────────────────────────────────────────────────────────
log "GPU status:"
nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader 2>/dev/null \
    || log "WARNING: nvidia-smi not available"

# ── Setup venvs (idempotent) ──────────────────────────────────────────────────
setup_all_venvs

# ── HSM-LCR docker services (etcd + milvus) ──────────────────────────────────
log "Starting HSM-LCR Docker services..."
cd "$HOME/HSM_LCR"
docker compose up -d

log "Waiting for Milvus..."
for i in $(seq 1 18); do
    curl -sf http://localhost:9091/healthz &>/dev/null \
        && log "Milvus ready" && break
    [[ $i -eq 18 ]] && { log "Milvus timeout"; exit 1; }
    sleep 5
done

# ── 5个项目API ────────────────────────────────────────────────────────────────
log "Starting project APIs (backbone: $BACKBONE_MODEL)..."

# HSM-LCR :8000 — GPU加速sentence-transformers
start_api hsm "$HOME/HSM_LCR" "serving.api:app" 8000 /tmp/hsm_api.log \
    MLFLOW_TRACKING_URI=http://localhost:5000 \
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317

# RecurLM :8001 — Titans++ with backbone LLM
start_api recurlm "$HOME/RecurLM" "app.main:app" 8002 /tmp/recurlm_api.log \
    BACKBONE_MODEL="$BACKBONE_MODEL" \
    NUM_GPUS_PER_REPLICA=1 \
    RAY_ADDRESS=local \
    METRICS_PORT=8003 \
    MLFLOW_TRACKING_URI=http://localhost:5000 \
    MLFLOW_EXPERIMENT=recurlm

# RLS :8030
start_api rls "$HOME/RLS" "app.main:app" 8030 /tmp/rls_api.log \
    MLFLOW_TRACKING_URI=http://localhost:5000 \
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317

# Social-MoE :8020 — CodeLlama / TinyLlama via Ray Serve
start_api socialmoe "$HOME/Social_MoE" "main:app" 8020 /tmp/socialmoe_api.log \
    RAY_ADDRESS=local \
    CODE_MODEL_ID="$SOCIAL_MOE_MODEL" \
    MLFLOW_TRACKING_URI=http://localhost:5000

# BV-ToT :8040 — gateway venv，vllm-server用Docker
log "Starting BV-ToT vllm-server (Docker, model: $BVTOT_MODEL)..."
docker compose \
    -f "$HOME/BV-ToT/infra/docker-compose.yml" \
    --env-file "$HOME/BV-ToT/.env" \
    up -d vllm-server worker-node

log "Waiting for vllm-server (downloads model on first run, may take a few minutes)..."
for i in $(seq 1 60); do
    curl -sf http://localhost:8080/health &>/dev/null \
        && log "vllm-server ready" && break
    [[ $i -eq 60 ]] && { log "WARNING: vllm-server timeout, gateway will use circuit breaker"; break; }
    sleep 10
done

start_api bvtot "$HOME/BV-ToT" "gateway.main:app" 8040 /tmp/bvtot_api.log \
    MLFLOW_TRACKING_URI=http://localhost:5000 \
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 \
    REDIS_URL=redis://localhost:6379/3 \
    NEO4J_URI=bolt://localhost:7687 \
    GPU_WORKER_TARGET=localhost:50051 \
    VLLM_MODEL="$BVTOT_MODEL"

# ── 状态汇报 ──────────────────────────────────────────────────────────────────
sleep 8
log "=== API status ==="
for entry in "HSM-LCR:8000" "RecurLM:8002" "RLS:8030" "Social-MoE:8020" "BV-ToT:8040"; do
    name="${entry%%:*}"
    port="${entry##*:}"
    if ss -tlnp 2>/dev/null | grep -q ":$port "; then
        log "  ✓ $name :$port"
    else
        log "  ✗ $name :$port — check /tmp/${name,,}_api.log"
    fi
done

#!/usr/bin/env bash
# scripts/deploy_gcp.sh — bootstrap HSM-LCR on a fresh GCP Linux VM
#
# Run as the non-root user (sudo access required for apt / docker group):
#   bash scripts/deploy_gcp.sh
#
# What it does:
#   1. Install system deps (Python 3.12, Docker CE, git)
#   2. Clone / update the repo (full-engineering branch)
#   3. Create .env
#   4. Build Python venv + install requirements
#   5. docker compose up -d   (all services)
#   6. Wait for Milvus / Neo4j health
#   7. Create Milvus collections
#   8. Ingest sample document
#   9. Start FastAPI (background)
#  10. Smoke-test POST /reason

set -euo pipefail

REPO_URL="https://github.com/bfstone25-stack/HSM_LCR.git"
BRANCH="full-engineering"
PROJECT_DIR="$HOME/HSM_LCR"
PYTHON="python3.12"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}[deploy]${NC} $*"; }
warn() { echo -e "${YELLOW}[warn]${NC}  $*"; }
die()  { echo -e "${RED}[error]${NC} $*"; exit 1; }

# ── 1. System dependencies ────────────────────────────────────────────────────
log "Installing system packages …"
sudo apt-get update -qq
sudo apt-get install -y -qq \
    git curl wget software-properties-common \
    build-essential ca-certificates gnupg lsb-release

# Python 3.12 via deadsnakes PPA (not in default Ubuntu 20/22 repos)
if ! command -v python3.12 &>/dev/null; then
    log "Adding deadsnakes PPA for Python 3.12 …"
    sudo add-apt-repository -y ppa:deadsnakes/ppa
    sudo apt-get update -qq
fi
sudo apt-get install -y -qq python3.12 python3.12-venv python3.12-dev

# Docker CE (skip if already installed)
if ! command -v docker &>/dev/null; then
    log "Installing Docker CE …"
    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
        | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg
    echo \
      "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
      https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" \
      | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
    sudo apt-get update -qq
    sudo apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-compose-plugin
    sudo usermod -aG docker "$USER"
    warn "Added $USER to docker group. If docker commands fail, run: newgrp docker"
fi

# ── 2. Clone / update repo ────────────────────────────────────────────────────
if [ -d "$PROJECT_DIR/.git" ]; then
    log "Repo exists — pulling latest $BRANCH …"
    git -C "$PROJECT_DIR" fetch origin
    git -C "$PROJECT_DIR" checkout "$BRANCH"
    git -C "$PROJECT_DIR" reset --hard "origin/$BRANCH"
else
    log "Cloning $REPO_URL ($BRANCH) …"
    git clone --branch "$BRANCH" "$REPO_URL" "$PROJECT_DIR"
fi
cd "$PROJECT_DIR"

# ── 3. Create .env ────────────────────────────────────────────────────────────
if [ ! -f .env ]; then
    log "Creating .env …"
    cat > .env <<'ENV'
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
MILVUS_HOST=localhost
MILVUS_PORT=19530
REDIS_URL=redis://localhost:6380/0
MLFLOW_TRACKING_URI=http://localhost:5002
OTEL_ENDPOINT=http://localhost:4318
ANTHROPIC_API_KEY=
ENV
    log ".env created (set ANTHROPIC_API_KEY if you want real LLM answers)"
else
    log ".env already exists — skipping"
fi

# ── 4. Python venv ────────────────────────────────────────────────────────────
log "Setting up Python venv …"
$PYTHON -m venv .venv
source .venv/bin/activate

# On Linux we can use a newer torch; setuptools pin stays for pymilvus
pip install --quiet --upgrade pip
pip install --quiet "setuptools>=69.0.0,<80"
pip install --quiet -r requirements.txt

log "Python deps installed ($(python --version))"

# ── 5. Docker services ────────────────────────────────────────────────────────
log "Starting Docker services …"
# Use 'docker compose' (plugin) or fall back to 'docker-compose'
DC="docker compose"
$DC version &>/dev/null || DC="docker-compose"

$DC up -d

# ── 6. Wait for health ────────────────────────────────────────────────────────
log "Waiting for Milvus to be healthy (up to 120 s) …"
for i in $(seq 1 24); do
    if curl -sf http://localhost:9091/healthz &>/dev/null; then
        log "Milvus ready (${i}×5 s)"
        break
    fi
    [ "$i" -eq 24 ] && die "Milvus did not become healthy in time"
    sleep 5
done

log "Waiting for Neo4j bolt …"
for i in $(seq 1 24); do
    if $DC exec -T neo4j cypher-shell -u neo4j -p password "RETURN 1" &>/dev/null; then
        log "Neo4j ready"
        break
    fi
    [ "$i" -eq 24 ] && die "Neo4j did not become ready in time"
    sleep 5
done

# ── 7. Milvus collections ─────────────────────────────────────────────────────
log "Creating Milvus collections …"
PYTHONPATH=. python scripts/create_milvus_collections.py

# ── 8. Ingest sample ─────────────────────────────────────────────────────────
log "Ingesting data/sample.txt …"
PYTHONPATH=. python scripts/ingest.py --file data/sample.txt --doc-id doc-001

# ── 9. Start API ──────────────────────────────────────────────────────────────
log "Starting FastAPI on :8000 (background) …"
nohup uvicorn serving.api:app --host 0.0.0.0 --port 8000 \
    > /tmp/hsm_api.log 2>&1 &
API_PID=$!
echo "$API_PID" > /tmp/hsm_api.pid
sleep 4  # let uvicorn bind

# ── 10. Smoke test ────────────────────────────────────────────────────────────
log "Running smoke test …"
RESPONSE=$(curl -sf -X POST http://localhost:8000/reason \
    -H "Content-Type: application/json" \
    -d '{"query": "What is hierarchical sparse attention?"}' || echo "FAILED")

if echo "$RESPONSE" | grep -q "answer"; then
    log "✓ POST /reason returned a valid response"
    echo "$RESPONSE" | python3 -c "import sys,json; d=json.load(sys.stdin); print('  answer:', d.get('answer','')[:120])"
else
    warn "Smoke test response: $RESPONSE"
    warn "Check logs: tail -f /tmp/hsm_api.log"
fi

echo ""
log "═══════════════════════════════════════════════"
log "  HSM-LCR is running on this VM"
log ""
log "  API          http://$(curl -s ifconfig.me 2>/dev/null || echo '<VM-IP>'):8000"
log "  Neo4j UI     http://localhost:7474"
log "  MLflow UI    http://localhost:5002"
log "  Grafana      http://localhost:3001  (admin/admin)"
log "  Jaeger UI    http://localhost:16687"
log ""
log "  API log:     tail -f /tmp/hsm_api.log"
log "  Stop API:    kill \$(cat /tmp/hsm_api.pid)"
log "  Stop docker: docker compose down"
log "═══════════════════════════════════════════════"

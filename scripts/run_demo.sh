#!/usr/bin/env bash
# scripts/run_demo.sh — end-to-end demo runner
#
# Steps:
#   1. Start all infrastructure (docker compose up)
#   2. Wait for services to be healthy
#   3. Create Milvus collections
#   4. Ingest sample document
#   5. Start API server (background)
#   6. Test /reason endpoint
#
# Usage:
#   bash scripts/run_demo.sh
#   bash scripts/run_demo.sh --doc data/my_paper.txt --doc-id my-paper
#
# Optional env:
#   ANTHROPIC_API_KEY=sk-ant-... bash scripts/run_demo.sh   (enables real LLM answers)

set -euo pipefail
cd "$(dirname "$0")/.."   # always run from project root

DOC_FILE="${1:-data/sample.txt}"
DOC_ID="${2:-doc-001}"
API_PORT=8000

source .venv/bin/activate

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║          HSM-LCR End-to-End Demo                    ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# ── Step 1: Start infrastructure ─────────────────────────────────────────────
echo "▶ Step 1/6  Starting Docker services …"
docker compose up -d
echo "  Services started."
echo ""

# ── Step 2: Wait for services ─────────────────────────────────────────────────
echo "▶ Step 2/6  Waiting for services to be healthy …"

wait_for() {
    local name=$1 url=$2 retries=30
    echo -n "  Waiting for $name "
    for i in $(seq 1 $retries); do
        if curl -sf "$url" > /dev/null 2>&1; then
            echo " ✓"
            return 0
        fi
        echo -n "."
        sleep 3
    done
    echo " ✗ TIMEOUT"
    return 1
}

wait_for "Milvus"    "http://localhost:9091/healthz"
wait_for "Neo4j"     "http://localhost:7474"
wait_for "Redis"     "http://localhost:6379" || true  # redis has no HTTP health endpoint

# Give Milvus a moment to finish indexing setup
sleep 5
echo ""

# ── Step 3: Create Milvus collections ────────────────────────────────────────
echo "▶ Step 3/6  Creating Milvus collections …"
python scripts/create_milvus_collections.py
echo ""

# ── Step 4: Ingest sample document ───────────────────────────────────────────
echo "▶ Step 4/6  Ingesting document: $DOC_FILE (doc_id=$DOC_ID) …"
python scripts/ingest.py --file "$DOC_FILE" --doc-id "$DOC_ID"
echo ""

# ── Step 5: Start API server ──────────────────────────────────────────────────
echo "▶ Step 5/6  Starting API server on port $API_PORT …"

# Kill any previous instance on the same port
lsof -ti tcp:$API_PORT | xargs kill -9 2>/dev/null || true

uvicorn serving.api:app --host 0.0.0.0 --port $API_PORT --log-level warning &
API_PID=$!
echo "  API PID: $API_PID"

# Wait for the API to be ready
echo -n "  Waiting for API "
for i in $(seq 1 20); do
    if curl -sf "http://localhost:$API_PORT/health" > /dev/null 2>&1; then
        echo " ✓"
        break
    fi
    echo -n "."
    sleep 1
done
echo ""

# ── Step 6: Run a test query ──────────────────────────────────────────────────
echo "▶ Step 6/6  Sending test query …"
echo ""

RESPONSE=$(curl -s -X POST "http://localhost:$API_PORT/reason" \
  -H "Content-Type: application/json" \
  -d "{\"doc_id\": \"$DOC_ID\", \"query\": \"What is Hierarchical Sparse Attention and how does it work?\"}")

echo "  Query: What is Hierarchical Sparse Attention and how does it work?"
echo ""
echo "  Response:"
echo "$RESPONSE" | python3 -c "
import json, sys
data = json.load(sys.stdin)
print('  Answer:', data.get('answer','(empty)')[:500])
print('  Cached:', data.get('cached', False))
print('  Trace: ', data.get('trace', {}))
" 2>/dev/null || echo "$RESPONSE"

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║  Demo complete!  API running at http://localhost:$API_PORT ║"
echo "║                                                      ║"
echo "║  Dashboards:                                         ║"
echo "║    Grafana     → http://localhost:3000  (admin/admin)║"
echo "║    Prometheus  → http://localhost:9090               ║"
echo "║    Jaeger      → http://localhost:16686              ║"
echo "║    Neo4j       → http://localhost:7474               ║"
echo "║                                                      ║"
echo "║  To stop: docker compose down && kill $API_PID       ║"
echo "╚══════════════════════════════════════════════════════╝"

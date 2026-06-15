#!/usr/bin/env bash
# scripts/mac_tunnel.sh — forward GCP VM service ports to localhost on Mac
#
# Usage:
#   bash scripts/mac_tunnel.sh          # start tunnel (blocks; Ctrl-C to stop)
#   bash scripts/mac_tunnel.sh start    # background mode
#   bash scripts/mac_tunnel.sh stop     # kill background tunnel
#
# After running, open in browser:
#   HSM-LCR API   http://localhost:8010
#   MLflow        http://localhost:5002
#   Grafana       http://localhost:3001  (admin/admin)
#   Neo4j         http://localhost:7474
#   Jaeger        http://localhost:16687
#   Prometheus    http://localhost:9090

VM=blaze-dev-vm
ZONE=us-central1-a
PID_FILE=/tmp/hsm_tunnel.pid

PORTS=(
    8010   # HSM-LCR API
    5002   # MLflow
    3001   # Grafana
    7474   # Neo4j browser
    16687  # Jaeger UI
    9090   # Prometheus
)

build_L_flags() {
    for p in "${PORTS[@]}"; do echo -n "-L ${p}:localhost:${p} "; done
}

case "${1:-foreground}" in
    stop)
        if [ -f "$PID_FILE" ]; then
            kill "$(cat $PID_FILE)" 2>/dev/null && echo "Tunnel stopped" || echo "Already stopped"
            rm -f "$PID_FILE"
        else
            echo "No tunnel PID file found"
        fi
        ;;
    start)
        echo "Starting tunnel in background..."
        # shellcheck disable=SC2046
        gcloud compute ssh "$VM" --zone="$ZONE" \
            --ssh-flag="$(build_L_flags) -N -o ServerAliveInterval=30" \
            -- -N &
        echo $! > "$PID_FILE"
        sleep 2
        echo "Tunnel running (PID $(cat $PID_FILE)). Open:"
        echo "  HSM-LCR API  → http://localhost:8010"
        echo "  MLflow       → http://localhost:5002"
        echo "  Grafana      → http://localhost:3001"
        echo "  Neo4j        → http://localhost:7474"
        echo "  Jaeger       → http://localhost:16687"
        echo "  Prometheus   → http://localhost:9090"
        echo ""
        echo "Stop with: bash scripts/mac_tunnel.sh stop"
        ;;
    *)
        echo "Tunnel active (Ctrl-C to stop). Ports:"
        echo "  8010 HSM API | 5002 MLflow | 3001 Grafana | 7474 Neo4j | 16687 Jaeger | 9090 Prometheus"
        # shellcheck disable=SC2046
        gcloud compute ssh "$VM" --zone="$ZONE" \
            --ssh-flag="$(build_L_flags) -N -o ServerAliveInterval=30" \
            -- -N
        ;;
esac

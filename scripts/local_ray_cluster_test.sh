# Clean up
ray stop --force
pkill -f ray || true
pkill -f uvicorn || true

# Allocate Ray port
RAY_PORT=$(scripts/alloc_ray_port.sh)
export RAY_ADDRESS=127.0.0.1:$RAY_PORT

# Start Ray
ray start --head --port=$RAY_PORT

# IMPORTANT: Serve must be started FIRST with NoServer
python - <<'PY'
from serving.api import deploy
deploy()
PY

# Now start FastAPI
uvicorn serving.api:app --host 0.0.0.0 --port 8001



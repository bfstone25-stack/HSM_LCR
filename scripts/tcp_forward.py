#!/usr/bin/env python3
"""Simple TCP forwarder: listen 0.0.0.0:5001 -> forward to 127.0.0.1:5000.

Why: MLflow's gunicorn binds inside the container in a way Docker's direct
port map can't reach reliably; this forwarder exposes it on container:5001,
which docker-compose maps to host :5010. Mounted read-only into the mlflow
container and kept alive by a restart loop in the compose command, so a fresh
`docker compose up` always makes MLflow reachable at http://localhost:5010.
"""
import socket, threading

def forward(src, dst):
    try:
        while True:
            data = src.recv(4096)
            if not data:
                break
            dst.sendall(data)
    except Exception:
        pass
    finally:
        for s in (src, dst):
            try:
                s.close()
            except Exception:
                pass

def handle(conn):
    try:
        up = socket.create_connection(('127.0.0.1', 5000), timeout=10)
        threading.Thread(target=forward, args=(conn, up), daemon=True).start()
        threading.Thread(target=forward, args=(up, conn), daemon=True).start()
    except Exception as e:
        print(f"upstream error: {e}", flush=True)
        conn.close()

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(('0.0.0.0', 5001))
srv.listen(50)
print("TCP forwarder: 0.0.0.0:5001 -> 127.0.0.1:5000", flush=True)
while True:
    conn, _ = srv.accept()
    threading.Thread(target=handle, args=(conn,), daemon=True).start()

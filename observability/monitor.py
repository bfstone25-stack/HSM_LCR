
"""Prometheus metrics for HSM-LCR.

This module provides a minimal set of metrics:
- Total request count.
- Stage latency histogram.
- MMF alpha gauge (for debugging how much LTM vs WM is used).
"""

from __future__ import annotations

import time

from prometheus_client import Counter, Histogram, Gauge, start_http_server


REQUEST_COUNT = Counter("lcr_request_total", "Total LCR requests processed")
STAGE_LATENCY = Histogram(
    "lcr_stage_duration_seconds",
    "Time spent in each LCR stage",
    ["stage_name"],
)
MMF_ALPHA_GAUGE = Gauge(
    "hsa_mmf_alpha_value",
    "Current alpha_t gating value from HSA layer",
)


class LCRMonitor:
    """Simple helper for recording metrics.

    In production you would instantiate this once (e.g., in main.py)
    and reuse it throughout the pipeline.
    """

    def __init__(self, port: int = 8000) -> None:
        # Start Prometheus HTTP endpoint
        try:
            start_http_server(port)
        except OSError:
            # Port may already be in use, ignore in that case
            pass

    def record_alpha(self, alpha_value: float) -> None:
        MMF_ALPHA_GAUGE.set(alpha_value)

    def track_stage(self, stage_name: str):
        """Context manager for measuring stage latency.

        Example:
            with monitor.track_stage("focus"):
                run_focus()
        """

        class _StageTimer:
            def __enter__(self_nonlocal):
                self_nonlocal.start_time = time.time()

            def __exit__(self_nonlocal, exc_type, exc, tb):
                duration = time.time() - self_nonlocal.start_time
                STAGE_LATENCY.labels(stage_name=stage_name).observe(duration)

        return _StageTimer()


# Optional global monitor instance
monitor = LCRMonitor()

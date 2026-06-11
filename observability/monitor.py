"""Observability: Prometheus metrics + optional OpenTelemetry tracing.

Metrics
-------
Prometheus counters/histograms are always active.  Start the scrape
endpoint once at process startup:

    from observability.monitor import start_metrics_server
    start_metrics_server()

Then record events anywhere:

    REQUEST_COUNT.labels(status="ok").inc()
    with track_stage("focus"):
        ...

Tracing
-------
Set ENABLE_TRACING=true in your environment to activate Jaeger export.
Each LCR stage creates a child span automatically when you use
`get_tracer()`.  If tracing is disabled, a no-op tracer is returned so
call-sites require no guard.
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Generator

from prometheus_client import Counter, Histogram, Gauge, start_http_server

from config.settings import settings

logger = logging.getLogger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────

REQUEST_COUNT = Counter(
    "lcr_request_total",
    "Total LCR /reason requests",
    ["status"],            # "ok" | "error" | "cached"
)

STAGE_LATENCY = Histogram(
    "lcr_stage_duration_seconds",
    "Latency per LCR pipeline stage",
    ["stage"],             # "focus" | "refine" | "integrate"
)

MMF_ALPHA = Gauge(
    "hsa_mmf_alpha_value",
    "Mean alpha_t gate value from the HSA layer (LTM vs WM balance)",
)

CIRCUIT_BREAKER_STATE = Gauge(
    "storage_circuit_breaker_open",
    "1 when a storage circuit breaker is OPEN, 0 otherwise",
    ["store"],             # "neo4j" | "milvus"
)


def start_metrics_server() -> None:
    """Start the Prometheus HTTP scrape endpoint (call once at startup)."""
    try:
        start_http_server(settings.METRICS_PORT)
        logger.info("Prometheus metrics available on port %d", settings.METRICS_PORT)
    except OSError:
        logger.warning("Metrics port %d already in use — skipping", settings.METRICS_PORT)


@contextlib.contextmanager
def track_stage(stage_name: str) -> Generator[None, None, None]:
    """Context manager: measures stage wall-time and records the histogram."""
    start = time.perf_counter()
    try:
        yield
    finally:
        STAGE_LATENCY.labels(stage=stage_name).observe(time.perf_counter() - start)


# ── OpenTelemetry tracing (optional) ─────────────────────────────────────────

def _build_tracer():
    """Return an OpenTelemetry tracer, or a no-op object if tracing is off."""
    if not settings.ENABLE_TRACING:
        return _NoOpTracer()

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource

        resource = Resource({"service.name": settings.OTEL_SERVICE_NAME})
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.OTEL_ENDPOINT))
        )
        trace.set_tracer_provider(provider)
        logger.info("OpenTelemetry tracing → %s", settings.OTEL_ENDPOINT)
        return trace.get_tracer(settings.OTEL_SERVICE_NAME)
    except Exception as exc:
        logger.warning("OpenTelemetry setup failed (%s); falling back to no-op", exc)
        return _NoOpTracer()


class _NoOpTracer:
    """Drop-in replacement so call-sites never need to guard on tracing."""

    @contextlib.contextmanager
    def start_as_current_span(self, name: str, **kwargs):  # noqa: ANN001
        yield self

    def set_attribute(self, key: str, value: object) -> None:
        pass


# Module-level singleton — call get_tracer() everywhere instead of importing
# the raw object so the lazy init happens only once.
_tracer = None


def get_tracer():
    global _tracer
    if _tracer is None:
        _tracer = _build_tracer()
    return _tracer

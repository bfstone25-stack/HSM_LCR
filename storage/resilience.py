"""Circuit breaker + retry utility for storage clients.

Usage:
    breaker = CircuitBreaker(failure_threshold=5, recovery_timeout=30.0)

    # Wraps any callable; raises RuntimeError if circuit is OPEN.
    result = breaker.call(my_function, arg1, arg2)

    # Check state for logging/metrics.
    print(breaker.state)  # "closed" | "open" | "half_open"
"""

from __future__ import annotations

import logging
import threading
import time
from enum import Enum
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class _State(Enum):
    CLOSED = "closed"       # normal operation
    OPEN = "open"           # failing fast — no calls forwarded
    HALF_OPEN = "half_open" # one trial call to probe recovery


class CircuitBreaker:
    """Thread-safe 3-state circuit breaker.

    State machine:
        CLOSED  -- N failures -->  OPEN
        OPEN    -- timeout    -->  HALF_OPEN
        HALF_OPEN -- success  -->  CLOSED
        HALF_OPEN -- failure  -->  OPEN
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        name: str = "circuit",
    ) -> None:
        self._threshold = failure_threshold
        self._recovery_timeout = recovery_timeout
        self._name = name

        self._state = _State.CLOSED
        self._failures = 0
        self._last_failure_time = 0.0
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        return self._state.value

    def call(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Execute func through the breaker; raises RuntimeError if OPEN."""
        with self._lock:
            if self._state == _State.OPEN:
                elapsed = time.monotonic() - self._last_failure_time
                if elapsed >= self._recovery_timeout:
                    logger.info("CircuitBreaker[%s] → HALF_OPEN (probing)", self._name)
                    self._state = _State.HALF_OPEN
                else:
                    raise RuntimeError(
                        f"CircuitBreaker[{self._name}] is OPEN "
                        f"(retry in {self._recovery_timeout - elapsed:.1f}s)"
                    )

        try:
            result = func(*args, **kwargs)
        except Exception as exc:
            self._on_failure()
            raise

        self._on_success()
        return result

    # ── internal helpers ────────────────────────────────────────────────

    def _on_success(self) -> None:
        with self._lock:
            if self._state == _State.HALF_OPEN:
                logger.info("CircuitBreaker[%s] → CLOSED (recovered)", self._name)
            self._state = _State.CLOSED
            self._failures = 0

    def _on_failure(self) -> None:
        with self._lock:
            self._failures += 1
            self._last_failure_time = time.monotonic()
            if self._failures >= self._threshold or self._state == _State.HALF_OPEN:
                logger.warning(
                    "CircuitBreaker[%s] → OPEN (failures=%d)",
                    self._name,
                    self._failures,
                )
                self._state = _State.OPEN


def retry(func: Callable[..., T], attempts: int = 3, base_delay: float = 1.0) -> T:
    """Simple exponential-backoff retry (synchronous).

    Retries on any exception.  Raises the last exception if all attempts fail.
    """
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            delay = base_delay * (2 ** attempt)
            logger.warning("Retry %d/%d failed (%s); waiting %.1fs", attempt + 1, attempts, exc, delay)
            time.sleep(delay)
    raise last_exc  # type: ignore[misc]

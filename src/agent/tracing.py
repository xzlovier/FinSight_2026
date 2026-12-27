"""Lightweight structured tracing for LLM and tool calls (Proof Task F4)."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import PROCESSED_DATA_DIR

DEFAULT_TRACE_LOG = PROCESSED_DATA_DIR / "agent_traces.jsonl"


def log_trace_event(
    event_name: str,
    route: str,
    latency_ms: float,
    input_chars: int = 0,
    output_chars: int = 0,
    metadata: dict[str, Any] | None = None,
    log_path: Path = DEFAULT_TRACE_LOG,
) -> dict[str, Any]:
    """Append a structured trace record with estimated tokens and latency."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event_name,
        "route": route,
        "latency_ms": round(latency_ms, 2),
        "est_input_tokens": max(1, input_chars // 4) if input_chars else 0,
        "est_output_tokens": max(1, output_chars // 4) if output_chars else 0,
        "metadata": metadata or {},
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return record


@contextmanager
def trace_span(event_name: str, route: str, input_text: str = "", log_path: Path = DEFAULT_TRACE_LOG) -> Iterator[dict[str, Any]]:
    """Context manager measuring latency and recording a trace event."""
    state: dict[str, Any] = {"output_text": "", "metadata": {}}
    start = time.perf_counter()
    try:
        yield state
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        log_trace_event(
            event_name=event_name,
            route=route,
            latency_ms=elapsed_ms,
            input_chars=len(input_text),
            output_chars=len(str(state.get("output_text", ""))),
            metadata=state.get("metadata"),
            log_path=log_path,
        )

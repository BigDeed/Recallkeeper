"""Dependency-free, thread-safe Prometheus metrics registry."""

from __future__ import annotations

import math
import threading


def escape_label_value(value: str) -> str:
    """Escape a Prometheus label value per exposition format 0.0.4."""
    return (
        value.replace("\\", "\\\\")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace('"', '\\"')
    )


def _format_float(value: float) -> str:
    if not math.isfinite(value) or value < 0.0:
        return "0"
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


class MetricsRegistry:
    """Tracks tool call counters/durations plus auth and rate-limit counters."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tool_calls: dict[tuple[str, str], int] = {}
        self._tool_duration_sum: dict[str, float] = {}
        self._tool_duration_count: dict[str, int] = {}
        self._auth_failures = 0
        self._rate_limited = 0
        self._audit_failures = 0

    def record_tool_call(self, tool: str, status: str, duration_seconds: float) -> None:
        """Record one completed tool invocation with status 'ok' or 'error'."""
        norm_status = "ok" if status == "ok" else "error"
        dur = duration_seconds if math.isfinite(duration_seconds) and duration_seconds >= 0.0 else 0.0
        with self._lock:
            key = (tool, norm_status)
            self._tool_calls[key] = self._tool_calls.get(key, 0) + 1
            self._tool_duration_sum[tool] = self._tool_duration_sum.get(tool, 0.0) + dur
            self._tool_duration_count[tool] = self._tool_duration_count.get(tool, 0) + 1

    def record_auth_failure(self) -> None:
        with self._lock:
            self._auth_failures += 1

    def record_rate_limited(self) -> None:
        with self._lock:
            self._rate_limited += 1

    def record_audit_failure(self) -> None:
        with self._lock:
            self._audit_failures += 1

    def render_prometheus(
        self,
        *,
        memories_total: int | None = None,
        embeddings_enabled: bool = False,
        embeddings_missing: int | None = None,
    ) -> str:
        """Render metrics in Prometheus exposition text format 0.0.4."""
        with self._lock:
            tool_calls = sorted(self._tool_calls.items())
            dur_sum = sorted(self._tool_duration_sum.items())
            dur_count = sorted(self._tool_duration_count.items())
            auth_failures = self._auth_failures
            rate_limited = self._rate_limited
            audit_failures = self._audit_failures

        lines: list[str] = [
            "# HELP recallkeeper_tool_calls_total Total MCP tool calls by tool and status.",
            "# TYPE recallkeeper_tool_calls_total counter",
        ]
        for (tool, status), count in tool_calls:
            etool = escape_label_value(tool)
            estatus = escape_label_value(status)
            lines.append(f'recallkeeper_tool_calls_total{{tool="{etool}",status="{estatus}"}} {count}')

        lines.extend(
            [
                "# HELP recallkeeper_tool_duration_seconds_sum Total MCP tool execution time in seconds.",
                "# TYPE recallkeeper_tool_duration_seconds_sum counter",
            ]
        )
        for tool, total in dur_sum:
            etool = escape_label_value(tool)
            lines.append(f'recallkeeper_tool_duration_seconds_sum{{tool="{etool}"}} {_format_float(total)}')

        lines.extend(
            [
                "# HELP recallkeeper_tool_duration_seconds_count Total timed MCP tool calls.",
                "# TYPE recallkeeper_tool_duration_seconds_count counter",
            ]
        )
        for tool, count in dur_count:
            etool = escape_label_value(tool)
            lines.append(f'recallkeeper_tool_duration_seconds_count{{tool="{etool}"}} {count}')

        lines.extend(
            [
                "# HELP recallkeeper_auth_failures_total Total rejected HTTP authentication attempts.",
                "# TYPE recallkeeper_auth_failures_total counter",
                f"recallkeeper_auth_failures_total {auth_failures}",
                "# HELP recallkeeper_rate_limited_total Total HTTP requests rejected by rate limiting.",
                "# TYPE recallkeeper_rate_limited_total counter",
                f"recallkeeper_rate_limited_total {rate_limited}",
                "# HELP recallkeeper_audit_failures_total Total failed compliance audit log writes.",
                "# TYPE recallkeeper_audit_failures_total counter",
                f"recallkeeper_audit_failures_total {audit_failures}",
                "# HELP recallkeeper_embeddings_enabled Whether embedding generation is enabled (1 or 0).",
                "# TYPE recallkeeper_embeddings_enabled gauge",
                f"recallkeeper_embeddings_enabled {1 if embeddings_enabled else 0}",
            ]
        )
        if memories_total is not None:
            lines.extend(
                [
                    "# HELP recallkeeper_memories_total Total non-forgotten memories in the store.",
                    "# TYPE recallkeeper_memories_total gauge",
                    f"recallkeeper_memories_total {int(memories_total)}",
                ]
            )
        if embeddings_missing is not None:
            lines.extend(
                [
                    "# HELP recallkeeper_embeddings_missing Non-forgotten memories missing an embedding vector.",
                    "# TYPE recallkeeper_embeddings_missing gauge",
                    f"recallkeeper_embeddings_missing {int(embeddings_missing)}",
                ]
            )
        return "\n".join(lines) + "\n"

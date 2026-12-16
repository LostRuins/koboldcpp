"""KoboldCpp integration facade for per-session context maintenance.

This module contains the application-facing policy logic while remaining
independent of the HTTP framework and Lite. KoboldCpp supplies the real
loaded-model tokenizer and generation callbacks.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

from context_manager import ContextManager, ContextManagementError
from context_management_api import ContextManagementAPI, ContextManagementHTTPError


def _header_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _header_int(headers: Mapping[str, Any], name: str, default: int) -> int:
    try:
        return int(headers.get(name, default))
    except (TypeError, ValueError):
        return default


class ContextManagementRuntime:
    """Bridge real KoboldCpp token accounting to the context state machine."""

    SESSION_HEADER = "X-KoboldCpp-Session-ID"
    ENABLED_HEADER = "X-KoboldCpp-Context-Management"
    NORMAL_HEADER = "X-KoboldCpp-Context-Normal-Threshold"
    CRITICAL_HEADER = "X-KoboldCpp-Context-Critical-Threshold"
    RESERVE_HEADER = "X-KoboldCpp-Context-Reserve"
    CONTINUATION_HEADER = "X-KoboldCpp-Context-Continuation"

    def __init__(self, manager: Optional[ContextManager] = None):
        self.api = ContextManagementAPI(manager)
        self.manager = self.api.manager

    def configure_from_headers(self, session_id: Optional[str], headers: Mapping[str, Any]) -> bool:
        """Apply the Lite policy for this request. Returns whether it is enabled."""
        if not session_id:
            return False
        enabled = _header_bool(headers.get(self.ENABLED_HEADER))
        config = {
            "enabled": enabled,
            "normal_threshold_percent": _header_int(headers, self.NORMAL_HEADER, 60),
            "critical_threshold_percent": _header_int(headers, self.CRITICAL_HEADER, 80),
            "maintenance_reserve_percent": _header_int(headers, self.RESERVE_HEADER, 20),
            "archive_before_compaction": True,
            "verify_checkpoint_before_reset": True,
        }
        self.manager.configure(session_id, config)
        return enabled

    def preflight_generation(
        self,
        session_id: Optional[str],
        headers: Mapping[str, Any],
        prompt: str,
        memory: str,
        context_limit: int,
        token_count: Callable[[str, bool], int],
    ) -> dict[str, Any]:
        """Check pressure before accepting a new generation.

        A request that first crosses the normal threshold is allowed to finish;
        maintenance begins after that response. A prompt already at the
        critical threshold is rejected so the client can compact before using
        the reserved context.
        """
        if not session_id or not self.configure_from_headers(session_id, headers):
            return {"allowed": True, "reason": "context_management_disabled"}

        continuation = _header_bool(headers.get(self.CONTINUATION_HEADER))
        before = self.manager.status(session_id)

        # If this is the first request after restoring a saved session or after
        # a server restart, the session manager may not yet know its prompt size.
        prompt_tokens = token_count(prompt or "", True)
        if memory:
            memory_tokens = token_count(memory, False)
            if prompt_tokens >= 0 and memory_tokens >= 0:
                prompt_tokens += memory_tokens
            else:
                prompt_tokens = -1

        if not isinstance(prompt_tokens, int) or prompt_tokens < 0 or context_limit <= 0:
            return {
                "allowed": False,
                "reason": "context_usage_unavailable",
                "status": before,
                "prompt_tokens": -1,
                "max_completion_tokens": 0,
            }

        after = before
        if isinstance(prompt_tokens, int) and prompt_tokens >= 0 and context_limit > 0:
            after = self.manager.observe_generation(
                session_id,
                prompt_tokens,
                0,
                context_limit,
                turn_continuation=continuation,
            ) or before

        # The 60% threshold is checked before accepting a new request. If the
        # assembled prompt is already at/above it, the request is deferred and
        # Lite can preserve it as the pending user turn during compaction. An
        # already-started tool/assistant continuation may finish, but only
        # within the critical ceiling and reserved maintenance headroom.
        allowed, reason = self.manager.preflight(
            session_id,
            turn_continuation=continuation,
        )

        # The effective generation ceiling is the stricter of the configured
        # critical threshold and the headroom required by the maintenance
        # reserve. SessionPolicy validates that these values are compatible.
        critical_percent = int(after.get("critical_threshold_percent", 80))
        reserve_percent = int(after.get("maintenance_reserve_percent", 20))
        effective_ceiling_percent = min(critical_percent, 100 - reserve_percent)
        critical_ceiling = int(context_limit * effective_ceiling_percent / 100)
        remaining_to_critical = max(0, critical_ceiling - prompt_tokens) if prompt_tokens >= 0 else 0
        if after.get("critical") or after.get("state") == "critical":
            grace = self.manager.critical_continuation_budget(session_id)
            physical_headroom = max(0, context_limit - prompt_tokens)
            max_completion_tokens = min(grace, physical_headroom)
        else:
            max_completion_tokens = remaining_to_critical

        if allowed and max_completion_tokens <= 0:
            allowed, reason = False, "context_maintenance_required"

        return {
            "allowed": allowed,
            "reason": reason,
            "status": after,
            "prompt_tokens": prompt_tokens,
            "max_completion_tokens": max_completion_tokens,
        }

    def record_generation(
        self,
        session_id: Optional[str],
        prompt_tokens: int,
        completion_tokens: int,
        context_limit: int,
        headers: Mapping[str, Any],
    ) -> Optional[dict[str, Any]]:
        if not session_id:
            return None
        # Keep the latest policy synchronized even if the user changed settings
        # without reloading Lite between requests.
        if not self.configure_from_headers(session_id, headers):
            return self.manager.status(session_id)
        return self.manager.observe_generation(
            session_id,
            prompt_tokens,
            completion_tokens,
            context_limit,
            turn_continuation=_header_bool(headers.get(self.CONTINUATION_HEADER)),
        )

    def get(self, path: str, session_id: Optional[str]) -> dict[str, Any]:
        return self.api.get(path, session_id)

    def post(
        self,
        path: str,
        session_id: Optional[str],
        body: Any,
        *,
        token_count: Optional[Callable[[str], int]] = None,
        generate: Optional[Callable[[str, int], Any]] = None,
        artifact_store: Any = None,
        progress: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        return self.api.post(
            path,
            session_id,
            body,
            token_count=token_count,
            generate=generate,
            artifact_store=artifact_store,
            progress=progress,
        )

    @staticmethod
    def error_payload(exc: Exception) -> tuple[int, dict[str, Any]]:
        if isinstance(exc, ContextManagementHTTPError):
            return exc.status_code, {"error": str(exc), "code": exc.code}
        if isinstance(exc, ContextManagementError):
            return 409, {"error": str(exc), "code": "invalid_transition"}
        return 500, {"error": str(exc), "code": "context_management_internal_error"}

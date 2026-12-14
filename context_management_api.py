"""Framework-neutral HTTP dispatcher for the context-management protocol.

KoboldCpp's request handler can delegate the new context-management routes here.
The dispatcher does not know about Lite, IndexedDB, MCP, or any persistence
provider. The frontend supplies archive/checkpoint references and SHA-256 values
after performing local read-back verification.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Optional

from context_manager import ContextManager, ContextManagementError
from context_compaction import CompactionConfig, compact_snapshot


class ContextManagementHTTPError(Exception):
    def __init__(self, status_code: int, message: str, code: str = "context_management_error"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class ContextManagementAPI:
    BASE = "/api/extra/context-management"

    def __init__(self, manager: Optional[ContextManager] = None):
        self.manager = manager or ContextManager()

    @staticmethod
    def _object(body: Any) -> dict[str, Any]:
        if body is None:
            return {}
        if isinstance(body, bytes):
            try:
                body = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ContextManagementHTTPError(400, "Request body must be valid UTF-8 JSON", "invalid_json") from exc
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except json.JSONDecodeError as exc:
                raise ContextManagementHTTPError(400, "Request body must be valid JSON", "invalid_json") from exc
        if not isinstance(body, dict):
            raise ContextManagementHTTPError(400, "Request body must be a JSON object", "invalid_body")
        return body

    def get(self, path: str, session_id: Optional[str] = None) -> dict[str, Any]:
        if path == f"{self.BASE}/capabilities":
            return self.manager.capabilities()
        if path == f"{self.BASE}/status":
            if not session_id:
                raise ContextManagementHTTPError(400, "X-KoboldCpp-Session-ID is required", "missing_session_id")
            try:
                return self.manager.status(session_id)
            except ContextManagementError as exc:
                raise ContextManagementHTTPError(400, str(exc), "invalid_session") from exc
        raise ContextManagementHTTPError(404, "Unknown context-management endpoint", "not_found")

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
        if not session_id:
            raise ContextManagementHTTPError(400, "X-KoboldCpp-Session-ID is required", "missing_session_id")
        data = self._object(body)
        try:
            if path == f"{self.BASE}/configure":
                return self.manager.configure(session_id, data.get("config", data))
            if path == f"{self.BASE}/begin":
                return self.manager.begin(
                    session_id,
                    force=data.get("force") is True,
                    context_limit=data.get("context_limit"),
                )
            if path == f"{self.BASE}/archive":
                return self.manager.record_archive(
                    session_id,
                    data.get("ticket", ""),
                    data.get("archive_ref", ""),
                    data.get("archive_sha256", ""),
                    verified=data.get("verified") is True,
                )
            if path == f"{self.BASE}/checkpoint":
                return self.manager.record_checkpoint(
                    session_id,
                    data.get("ticket", ""),
                    data.get("checkpoint_ref", ""),
                    data.get("checkpoint_sha256", ""),
                    verified=data.get("verified") is True,
                )
            if path == f"{self.BASE}/complete":
                return self.manager.complete(session_id, data.get("ticket", ""))
            if path == f"{self.BASE}/rollover":
                return self.manager.rollover(session_id, data.get("ticket", ""))
            if path == f"{self.BASE}/fail":
                return self.manager.fail(session_id, data.get("ticket", ""), data.get("reason", "Maintenance failed"))
            if path == f"{self.BASE}/compact":
                ticket = data.get("ticket", "")
                allowed, reason = self.manager.preflight(session_id, ticket)
                if not allowed:
                    raise ContextManagementHTTPError(409, reason, "maintenance_not_authorized")
                if token_count is None or generate is None:
                    raise ContextManagementHTTPError(501, "Model compaction callbacks are unavailable", "compaction_unavailable")
                status = self.manager.status(session_id)
                if not status.get("archive_verified"):
                    raise ContextManagementHTTPError(
                        409,
                        "Full-session archive must be persisted and verified before compaction",
                        "archive_not_verified",
                    )
                reserve_tokens = max(512, int(status["context_limit"] * status["maintenance_reserve_percent"] / 100))
                config = CompactionConfig(reserve_tokens=reserve_tokens)
                compacted = compact_snapshot(
                    data.get("snapshot"), token_count, generate, config,
                    artifact_store=artifact_store,
                    progress=progress,
                )
                compacted_json = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
                return {
                    "status": "compacted",
                    "session_id": session_id,
                    "compacted_state": compacted,
                    "checkpoint_sha256": hashlib.sha256(compacted_json.encode("utf-8")).hexdigest(),
                    "reserve_tokens": reserve_tokens,
                }
        except ContextManagementHTTPError:
            raise
        except ContextManagementError as exc:
            raise ContextManagementHTTPError(409, str(exc), "invalid_transition") from exc
        except Exception as exc:
            raise ContextManagementHTTPError(500, str(exc), "maintenance_failed") from exc
        raise ContextManagementHTTPError(404, "Unknown context-management endpoint", "not_found")

    @staticmethod
    def preflight(
        session_id: Optional[str],
        ticket: Optional[str] = None,
        api: Optional["ContextManagementAPI"] = None,
        *,
        turn_continuation: bool = False,
    ) -> tuple[bool, str]:
        if api is None:
            return True, "context_management_not_installed"
        try:
            return api.manager.preflight(session_id, ticket, turn_continuation=turn_continuation)
        except ContextManagementError as exc:
            return False, str(exc)

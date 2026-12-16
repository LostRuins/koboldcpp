"""KoboldCpp per-session automatic context-maintenance policy manager.

This module is deliberately independent of the UI, persistence provider, MCP,
and model family. The HTTP application supplies authoritative tokenizer usage
and coordinates the maintenance protocol.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


DEFAULT_NORMAL_THRESHOLD = 60
DEFAULT_CRITICAL_THRESHOLD = 80
DEFAULT_RESERVE_PERCENT = 20
DEFAULT_CRITICAL_TURN_GRACE_PERCENT = 3
DEFAULT_SESSION_TTL_SECONDS = 12 * 60 * 60
DEFAULT_MAX_SESSIONS = 1024
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
TICKET_RE = re.compile(r"^[A-Za-z0-9_-]{32,128}$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class ContextManagementError(ValueError):
    """Invalid request or rejected context-maintenance state transition."""


@dataclass
class SessionPolicy:
    enabled: bool = False
    normal_threshold_percent: int = DEFAULT_NORMAL_THRESHOLD
    critical_threshold_percent: int = DEFAULT_CRITICAL_THRESHOLD
    maintenance_reserve_percent: int = DEFAULT_RESERVE_PERCENT
    archive_before_compaction: bool = True
    verify_checkpoint_before_reset: bool = True

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ContextManagementError("enabled must be a boolean")
        numeric = (
            ("normal_threshold_percent", self.normal_threshold_percent),
            ("critical_threshold_percent", self.critical_threshold_percent),
            ("maintenance_reserve_percent", self.maintenance_reserve_percent),
        )
        for name, value in numeric:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ContextManagementError(f"{name} must be an integer")
        if not 20 <= self.normal_threshold_percent <= 75:
            raise ContextManagementError("normal_threshold_percent must be between 20 and 75")
        if not self.normal_threshold_percent + 5 <= self.critical_threshold_percent <= 95:
            raise ContextManagementError(
                "critical_threshold_percent must be at least 5 points above normal and no more than 95"
            )
        if not 5 <= self.maintenance_reserve_percent <= 35:
            raise ContextManagementError("maintenance_reserve_percent must be between 5 and 35")
        if self.critical_threshold_percent + self.maintenance_reserve_percent > 100:
            raise ContextManagementError(
                "critical_threshold_percent plus maintenance_reserve_percent must not exceed 100"
            )
        if not isinstance(self.archive_before_compaction, bool):
            raise ContextManagementError("archive_before_compaction must be a boolean")
        if not isinstance(self.verify_checkpoint_before_reset, bool):
            raise ContextManagementError("verify_checkpoint_before_reset must be a boolean")


@dataclass
class SessionState:
    session_id: str
    policy: SessionPolicy = field(default_factory=SessionPolicy)
    state: str = "normal"
    used_tokens: int = 0
    context_limit: int = 0
    utilization_percent: float = 0.0
    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
    last_observed_at: float = 0.0
    last_activity_at: float = field(default_factory=time.time)
    maintenance_ticket: Optional[str] = None
    archive_ref: Optional[str] = None
    archive_sha256: Optional[str] = None
    archive_verified: bool = False
    checkpoint_ref: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    checkpoint_verified: bool = False
    critical_reached: bool = False
    critical_turn_grace_remaining_tokens: int = 0
    last_error: Optional[str] = None
    rollover_count: int = 0
    rollover_session_id: Optional[str] = None


class ContextManager:
    """Thread-safe, bounded, per-session context policy and state machine."""

    ACTIVE_STATES = {"maintenance", "rollover_ready"}
    BLOCKING_STATES = {"maintenance_due", "critical", "maintenance", "rollover_ready", "maintenance_failed"}

    def __init__(
        self,
        session_ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
    ) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionState] = {}
        self._session_ttl_seconds = max(300, int(session_ttl_seconds))
        self._max_sessions = max(16, int(max_sessions))

    @staticmethod
    def validate_session_id(session_id: str) -> str:
        if not isinstance(session_id, str) or not SESSION_ID_RE.fullmatch(session_id):
            raise ContextManagementError("session_id must be 16-128 URL-safe characters")
        return session_id

    @staticmethod
    def validate_ticket(ticket: str) -> str:
        if not isinstance(ticket, str) or not TICKET_RE.fullmatch(ticket):
            raise ContextManagementError("Invalid maintenance ticket")
        return ticket

    @staticmethod
    def _validate_ref(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > 1024:
            raise ContextManagementError(f"{field_name} must be a non-empty reference (max 1024 characters)")
        return value.strip()

    @staticmethod
    def _validate_digest(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
            raise ContextManagementError(f"{field_name} must be a SHA-256 hex digest")
        return value.lower()

    def _prune_locked(self) -> None:
        now = time.time()
        expired = [
            sid for sid, session in self._sessions.items()
            if now - session.last_activity_at > self._session_ttl_seconds
            and session.state not in self.ACTIVE_STATES
            and not session.critical_reached
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
        if len(self._sessions) <= self._max_sessions:
            return
        removable = sorted(
            (session.last_activity_at, sid)
            for sid, session in self._sessions.items()
            if session.state not in self.ACTIVE_STATES and not session.critical_reached
        )
        while len(self._sessions) > self._max_sessions and removable:
            _, sid = removable.pop(0)
            self._sessions.pop(sid, None)

    def _get_or_create_locked(self, session_id: str) -> SessionState:
        sid = self.validate_session_id(session_id)
        self._prune_locked()
        session = self._sessions.get(sid)
        if session is None:
            session = SessionState(session_id=sid)
            self._sessions[sid] = session
        session.last_activity_at = time.time()
        return session

    def configure(self, session_id: str, config: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(config, dict):
            raise ContextManagementError("config must be a JSON object")
        allowed = {
            "enabled", "normal_threshold_percent", "critical_threshold_percent",
            "maintenance_reserve_percent", "archive_before_compaction",
            "verify_checkpoint_before_reset",
        }
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise ContextManagementError(f"Unknown configuration fields: {', '.join(unknown)}")
        with self._lock:
            session = self._get_or_create_locked(session_id)
            values = asdict(session.policy)
            values.update(config)
            policy = SessionPolicy(**values)
            policy.validate()
            session.policy = policy
            if not policy.enabled and session.state not in self.ACTIVE_STATES:
                session.state = "normal"
                session.critical_reached = False
            return self._status_locked(session)

    def observe_generation(
        self,
        session_id: Optional[str],
        prompt_tokens: int,
        completion_tokens: int,
        context_limit: int,
        *,
        maintenance_request: bool = False,
        turn_continuation: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Record actual prompt+completion tokens for one completed generation."""
        if not session_id or maintenance_request:
            return None
        counts = (prompt_tokens, completion_tokens, context_limit)
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in counts):
            return None
        if context_limit <= 0:
            return None
        with self._lock:
            session = self._get_or_create_locked(session_id)
            if not session.policy.enabled:
                return self._status_locked(session)
            used = min(prompt_tokens + completion_tokens, context_limit)
            percentage = used * 100.0 / context_limit
            session.used_tokens = used
            session.context_limit = context_limit
            session.utilization_percent = percentage
            session.last_prompt_tokens = prompt_tokens
            session.last_completion_tokens = completion_tokens
            session.last_observed_at = time.time()
            was_critical = session.critical_reached or session.state == "critical"
            if session.state not in self.ACTIVE_STATES:
                if percentage >= session.policy.critical_threshold_percent:
                    session.state = "critical"
                    session.critical_reached = True
                    if not was_critical:
                        session.critical_turn_grace_remaining_tokens = max(
                            256, int(context_limit * DEFAULT_CRITICAL_TURN_GRACE_PERCENT / 100)
                        )
                elif percentage >= session.policy.normal_threshold_percent and session.state == "normal":
                    session.state = "maintenance_due"
            if was_critical and turn_continuation:
                session.critical_turn_grace_remaining_tokens = max(
                    0, session.critical_turn_grace_remaining_tokens - completion_tokens
                )
            return self._status_locked(session)

    def preflight(
        self,
        session_id: Optional[str],
        ticket: Optional[str] = None,
        *,
        turn_continuation: bool = False,
    ) -> tuple[bool, str]:
        """Block new turns at critical pressure; allow a bounded in-flight tool-turn continuation."""
        if not session_id:
            return True, "session_not_managed"
        sid = self.validate_session_id(session_id)
        with self._lock:
            session = self._sessions.get(sid)
            if session is None or not session.policy.enabled:
                return True, "session_not_managed"
            session.last_activity_at = time.time()
            if ticket:
                if session.state != "maintenance" or not secrets.compare_digest(
                    session.maintenance_ticket or "", ticket
                ):
                    return False, "invalid_maintenance_ticket"
                return True, "maintenance_authorized"
            if session.critical_reached or session.state == "critical":
                if turn_continuation and session.critical_turn_grace_remaining_tokens > 0:
                    return True, "critical_turn_continuation"
                return False, "context_maintenance_required"
            if session.state in {"maintenance_due", "maintenance_failed"}:
                # Permit only continuation of an already-started assistant/tool
                # turn. Do not admit a new user turn until maintenance succeeds.
                if turn_continuation:
                    return True, "maintenance_turn_continuation"
                return False, "context_maintenance_required"
            if session.state in self.BLOCKING_STATES:
                return False, "context_maintenance_required"
            return True, "ok"

    def critical_continuation_budget(self, session_id: str) -> int:
        sid = self.validate_session_id(session_id)
        with self._lock:
            session = self._sessions.get(sid)
            return session.critical_turn_grace_remaining_tokens if session else 0

    def begin(
        self,
        session_id: str,
        *,
        force: bool = False,
        context_limit: Optional[int] = None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._get_or_create_locked(session_id)
            if context_limit is not None:
                if isinstance(context_limit, bool) or not isinstance(context_limit, int) or context_limit <= 0:
                    raise ContextManagementError("context_limit must be a positive integer")
                if session.context_limit <= 0:
                    session.context_limit = context_limit
            if not session.policy.enabled:
                raise ContextManagementError("Context management is disabled for this session")
            if session.state not in {"maintenance_due", "critical", "maintenance_failed"}:
                if not (force and session.state == "normal"):
                    raise ContextManagementError(f"Maintenance is not due (state={session.state})")
            ticket = secrets.token_urlsafe(32)
            session.maintenance_ticket = ticket
            session.archive_ref = None
            session.archive_sha256 = None
            session.archive_verified = False
            session.checkpoint_ref = None
            session.checkpoint_sha256 = None
            session.checkpoint_verified = False
            session.last_error = None
            session.state = "maintenance"
            return {
                "status": "maintenance_started",
                "session_id": session.session_id,
                "ticket": ticket,
                "used_tokens": session.used_tokens,
                "context_limit": session.context_limit,
                "utilization_percent": round(session.utilization_percent, 2),
                "maintenance_reserve_tokens": max(
                    256,
                    int(session.context_limit * session.policy.maintenance_reserve_percent / 100),
                ),
                "critical": session.critical_reached,
            }

    def record_archive(
        self, session_id: str, ticket: str, archive_ref: str, archive_sha256: str,
        *, verified: bool,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._require_ticket_locked(session_id, ticket)
            if verified is not True:
                raise ContextManagementError("Archive must be read back and verified before compaction")
            session.archive_ref = self._validate_ref(archive_ref, "archive_ref")
            session.archive_sha256 = self._validate_digest(archive_sha256, "archive_sha256")
            session.archive_verified = True
            return self._status_locked(session)

    def record_checkpoint(
        self, session_id: str, ticket: str, checkpoint_ref: str, checkpoint_sha256: str,
        *, verified: bool,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._require_ticket_locked(session_id, ticket)
            if session.policy.verify_checkpoint_before_reset and verified is not True:
                raise ContextManagementError("Compacted checkpoint must be read back and verified")
            session.checkpoint_ref = self._validate_ref(checkpoint_ref, "checkpoint_ref")
            session.checkpoint_sha256 = self._validate_digest(checkpoint_sha256, "checkpoint_sha256")
            session.checkpoint_verified = bool(verified)
            return self._status_locked(session)

    def complete(self, session_id: str, ticket: str) -> dict[str, Any]:
        with self._lock:
            session = self._require_ticket_locked(
                session_id, ticket, allowed_states={"maintenance", "rollover_ready"}
            )
            if session.state == "rollover_ready":
                return self._status_locked(session)
            if session.policy.archive_before_compaction and not session.archive_verified:
                raise ContextManagementError("Cannot complete: full-session archive is not verified")
            if session.policy.verify_checkpoint_before_reset and not session.checkpoint_verified:
                raise ContextManagementError("Cannot complete: compacted checkpoint is not verified")
            session.state = "rollover_ready"
            return self._status_locked(session)

    def rollover(self, session_id: str, ticket: str) -> dict[str, Any]:
        with self._lock:
            old = self._require_ticket_locked(
                session_id, ticket, allowed_states={"rollover_ready", "archived"}
            )
            if old.state == "archived" and old.rollover_session_id:
                # Idempotent retry if the server completed rollover but the
                # HTTP response was lost before the client received it.
                return {
                    "status": "rollover_authorized",
                    "previous_session_id": old.session_id,
                    "session_id": old.rollover_session_id,
                    "policy": asdict(self._sessions[old.rollover_session_id].policy),
                    "idempotent_retry": True,
                }
            if old.state != "rollover_ready":
                raise ContextManagementError("Rollover is forbidden until archive and checkpoint verification succeed")
            new_session_id = secrets.token_urlsafe(24)
            new_state = SessionState(
                session_id=new_session_id,
                policy=SessionPolicy(**asdict(old.policy)),
                rollover_count=old.rollover_count + 1,
            )
            self._sessions[new_session_id] = new_state
            old.state = "archived"
            old.rollover_session_id = new_session_id
            # Keep the one-time ticket until the archived session expires so a
            # lost rollover response can be retried idempotently.
            old.last_activity_at = time.time()
            return {
                "status": "rollover_authorized",
                "previous_session_id": old.session_id,
                "session_id": new_session_id,
                "policy": asdict(new_state.policy),
                "idempotent_retry": False,
            }

    def fail(self, session_id: str, ticket: str, reason: str) -> dict[str, Any]:
        with self._lock:
            session = self._require_ticket_locked(session_id, ticket)
            session.last_error = str(reason or "Maintenance failed")[:1000]
            session.state = "maintenance_failed"
            session.maintenance_ticket = None
            return self._status_locked(session)

    def status(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            return self._status_locked(self._get_or_create_locked(session_id))

    def _require_ticket_locked(
        self,
        session_id: str,
        ticket: str,
        *,
        allowed_states: Optional[set[str]] = None,
    ) -> SessionState:
        sid = self.validate_session_id(session_id)
        self.validate_ticket(ticket)
        session = self._sessions.get(sid)
        states = allowed_states or {"maintenance"}
        if session is None or session.state not in states or not secrets.compare_digest(
            session.maintenance_ticket or "", ticket
        ):
            raise ContextManagementError("Maintenance ticket is invalid, expired, or no longer active")
        session.last_activity_at = time.time()
        return session

    def _status_locked(self, session: SessionState) -> dict[str, Any]:
        return {
            "supported": True,
            "protocol_version": 1,
            "session_id": session.session_id,
            "enabled": session.policy.enabled,
            "state": session.state,
            "maintenance_required": session.state in {"maintenance_due", "critical", "maintenance_failed"},
            "critical": session.critical_reached or session.state == "critical",
            "critical_turn_grace_remaining_tokens": session.critical_turn_grace_remaining_tokens,
            "used_tokens": session.used_tokens,
            "context_limit": session.context_limit,
            "utilization_percent": round(session.utilization_percent, 2),
            "normal_threshold_percent": session.policy.normal_threshold_percent,
            "critical_threshold_percent": session.policy.critical_threshold_percent,
            "maintenance_reserve_percent": session.policy.maintenance_reserve_percent,
            "archive_verified": session.archive_verified,
            "checkpoint_verified": session.checkpoint_verified,
            "archive_ref": session.archive_ref,
            "checkpoint_ref": session.checkpoint_ref,
            "last_error": session.last_error,
            "rollover_count": session.rollover_count,
            "last_observed_at": session.last_observed_at,
        }

    @staticmethod
    def capabilities() -> dict[str, Any]:
        return {
            "supported": True,
            "protocol_version": 1,
            "default_enabled": False,
            "normal_threshold_percent": DEFAULT_NORMAL_THRESHOLD,
            "critical_threshold_percent": DEFAULT_CRITICAL_THRESHOLD,
            "maintenance_reserve_percent": DEFAULT_RESERVE_PERCENT,
            "critical_turn_grace_percent": DEFAULT_CRITICAL_TURN_GRACE_PERCENT,
            "archive_before_compaction": True,
            "verify_checkpoint_before_reset": True,
            "session_header": "X-KoboldCpp-Session-ID",
            "maintenance_ticket_header": "X-KoboldCpp-Maintenance-Ticket",
            "states": [
                "normal", "maintenance_due", "critical", "maintenance",
                "rollover_ready", "archived", "maintenance_failed",
            ],
            "endpoints": {
                "capabilities": "GET /api/extra/context-management/capabilities",
                "status": "GET /api/extra/context-management/status",
                "configure": "POST /api/extra/context-management/configure",
                "begin": "POST /api/extra/context-management/begin",
                "archive": "POST /api/extra/context-management/archive",
                "compact": "POST /api/extra/context-management/compact",
                "checkpoint": "POST /api/extra/context-management/checkpoint",
                "complete": "POST /api/extra/context-management/complete",
                "rollover": "POST /api/extra/context-management/rollover",
                "fail": "POST /api/extra/context-management/fail",
            },
        }

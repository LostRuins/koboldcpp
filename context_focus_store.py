"""KoboldCpp-owned durable storage for Context Focus task snapshots.

This module is intentionally independent of ContextVault and MCP. It stores
complete task snapshots and transcript fragments in its own SQLite database.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping
from contextlib import contextmanager


class ContextFocusStoreError(RuntimeError):
    def __init__(self, message: str, code: str = "context_focus_error", status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def default_context_focus_db() -> str:
    override = os.environ.get("KOBOLD_CONTEXT_FOCUS_DB", "").strip()
    if override:
        return override
    if os.name == "nt":
        root = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return str(Path(root) / "KoboldCpp" / "ContextFocus" / "context_focus.sqlite3")
    root = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return str(Path(root) / "koboldcpp" / "context-focus" / "context_focus.sqlite3")


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ContextFocusStoreError(f"Task snapshot is not JSON-serializable: {exc}", "invalid_snapshot") from exc


class ContextFocusStore:
    MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
    TASK_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")

    def __init__(self, db_path: str | None = None):
        self.db_path = str(db_path or default_context_focus_db())
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @contextmanager
    def _connection(self):
        """Commit or roll back a unit of work and always close its SQLite handle."""
        conn = self._connect()
        try:
            yield conn
            if conn.in_transaction:
                conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize(self) -> None:
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS focus_sessions (
                    session_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL DEFAULT 'disabled',
                    activation_threshold_percent INTEGER NOT NULL DEFAULT 75,
                    min_tasks INTEGER NOT NULL DEFAULT 3,
                    active_task_id TEXT NOT NULL DEFAULT '',
                    manifest_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS focus_tasks (
                    session_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    objective TEXT NOT NULL DEFAULT '',
                    snapshot_json TEXT NOT NULL,
                    snapshot_sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    transcript_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY(session_id, task_id),
                    FOREIGN KEY(session_id) REFERENCES focus_sessions(session_id) ON DELETE CASCADE
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_focus_tasks_session_state ON focus_tasks(session_id, state, updated_at DESC)")

    @staticmethod
    def _ensure_session(conn: sqlite3.Connection, session_id: str, now: float) -> None:
        conn.execute(
            "INSERT OR IGNORE INTO focus_sessions(session_id, created_at, updated_at) VALUES(?,?,?)",
            (session_id, now, now),
        )

    @classmethod
    def _validate_ids(cls, session_id: str, task_id: str | None = None) -> tuple[str, str | None]:
        sid = str(session_id or "").strip()
        if not sid or len(sid) > 128:
            raise ContextFocusStoreError("A valid session_id is required", "missing_session_id")
        tid = str(task_id).strip() if task_id is not None else None
        if tid is not None and not cls.TASK_ID_RE.fullmatch(tid):
            raise ContextFocusStoreError("Invalid task_id", "invalid_task_id")
        return sid, tid

    def configure(self, session_id: str, config: Mapping[str, Any]) -> dict[str, Any]:
        sid, _ = self._validate_ids(session_id)
        mode = str(config.get("mode", "disabled"))
        if mode not in {"disabled", "automatic", "always"}:
            raise ContextFocusStoreError("Context Focus mode must be disabled, automatic or always", "invalid_mode")
        try:
            threshold = int(config.get("activation_threshold_percent", 75))
            min_tasks = int(config.get("min_tasks", 3))
        except (TypeError, ValueError) as exc:
            raise ContextFocusStoreError("Context Focus thresholds must be integers", "invalid_config") from exc
        if not 50 <= threshold <= 90 or not 2 <= min_tasks <= 32:
            raise ContextFocusStoreError("Threshold must be 50–90%; minimum task count must be 2–32", "invalid_config")
        now = time.time()
        with self._connection() as conn:
            self._ensure_session(conn, sid, now)
            conn.execute(
                "UPDATE focus_sessions SET mode=?, activation_threshold_percent=?, min_tasks=?, updated_at=? WHERE session_id=?",
                (mode, threshold, min_tasks, now, sid),
            )
        return self.status(sid)

    def _save_task_tx(
        self, conn: sqlite3.Connection, session_id: str, task_id: str,
        payload: Mapping[str, Any], state: str, now: float,
    ) -> dict[str, Any]:
        if state not in {"active", "offloaded", "completed", "legacy_archive"}:
            raise ContextFocusStoreError("Invalid stored task state", "invalid_task_state")
        if not isinstance(payload, Mapping):
            raise ContextFocusStoreError("Task snapshot must be an object", "invalid_snapshot")
        encoded = _canonical_json(dict(payload))
        raw = encoded.encode("utf-8")
        if len(raw) > self.MAX_SNAPSHOT_BYTES:
            raise ContextFocusStoreError(
                f"Task snapshot exceeds the {self.MAX_SNAPSHOT_BYTES // (1024 * 1024)} MiB storage limit",
                "snapshot_too_large", 413,
            )
        digest = hashlib.sha256(raw).hexdigest()
        task = payload.get("task") if isinstance(payload.get("task"), Mapping) else {}
        request = task.get("request", {}) if isinstance(task, Mapping) else {}
        objective = request if isinstance(request, str) else str(request.get("content") or request.get("text") or "")
        objective = objective.strip()[:1000]
        transcript = payload.get("transcript_messages")
        transcript_count = len(transcript) if isinstance(transcript, list) else 0
        existing = conn.execute(
            "SELECT created_at FROM focus_tasks WHERE session_id=? AND task_id=?", (session_id, task_id)
        ).fetchone()
        created_at = float(existing["created_at"]) if existing else now
        conn.execute("""
            INSERT INTO focus_tasks(session_id,task_id,state,objective,snapshot_json,snapshot_sha256,size_bytes,
                                    transcript_count,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(session_id,task_id) DO UPDATE SET
                state=excluded.state, objective=excluded.objective,
                snapshot_json=excluded.snapshot_json, snapshot_sha256=excluded.snapshot_sha256,
                size_bytes=excluded.size_bytes, transcript_count=excluded.transcript_count,
                updated_at=excluded.updated_at
        """, (session_id, task_id, state, objective, encoded, digest, len(raw), transcript_count, created_at, now))
        return {"task_id": task_id, "state": state, "sha256": digest, "size_bytes": len(raw),
                "transcript_count": transcript_count, "objective": objective, "created_at": created_at,
                "updated_at": now, "ref": f"context-focus://{session_id}/{task_id}"}

    def save_task(self, session_id: str, task_id: str, payload: Mapping[str, Any], state: str = "offloaded") -> dict[str, Any]:
        sid, tid = self._validate_ids(session_id, task_id)
        now = time.time()
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._ensure_session(conn, sid, now)
            result = self._save_task_tx(conn, sid, tid or "", payload, state, now)
            conn.execute("UPDATE focus_sessions SET updated_at=? WHERE session_id=?", (now, sid))
            conn.commit()
        # Independently read the committed row and re-verify its content hash
        # before reporting an offload as durable to Lite.
        verified = self.get_task(sid, tid or "")
        if verified.get("sha256") != result.get("sha256"):
            raise ContextFocusStoreError("Task snapshot failed post-commit read-back verification", "snapshot_integrity_failure", 500)
        return result

    def switch_task(
        self, session_id: str, target_task_id: str,
        current_task: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        sid, target = self._validate_ids(session_id, target_task_id)
        now = time.time()
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._ensure_session(conn, sid, now)
            previous = conn.execute("SELECT active_task_id FROM focus_sessions WHERE session_id=?", (sid,)).fetchone()
            previous_id = str(previous["active_task_id"] or "") if previous else ""
            if current_task and current_task.get("task"):
                current_id = str(current_task.get("task_id") or "").strip()
                _, current_id = self._validate_ids(sid, current_id)
                if current_id and current_id != target:
                    self._save_task_tx(conn, sid, current_id, current_task, "offloaded", now)
            row = conn.execute(
                "SELECT * FROM focus_tasks WHERE session_id=? AND task_id=?", (sid, target)
            ).fetchone()
            if row is None:
                conn.rollback()
                raise ContextFocusStoreError("Requested task snapshot was not found", "task_not_found", 404)
            payload_bytes = str(row["snapshot_json"]).encode("utf-8")
            if hashlib.sha256(payload_bytes).hexdigest() != row["snapshot_sha256"]:
                conn.rollback()
                raise ContextFocusStoreError("Stored task snapshot failed SHA-256 verification", "snapshot_integrity_failure", 500)
            conn.execute(
                "UPDATE focus_tasks SET state='offloaded', updated_at=? WHERE session_id=? AND state='active' AND task_id<>?",
                (now, sid, target),
            )
            conn.execute(
                "UPDATE focus_tasks SET state='active', updated_at=? WHERE session_id=? AND task_id=?",
                (now, sid, target),
            )
            conn.execute("UPDATE focus_sessions SET active_task_id=?, updated_at=? WHERE session_id=?", (target, now, sid))
            conn.commit()
            payload = json.loads(row["snapshot_json"])
            return {"status": "activated", "session_id": sid, "previous_task_id": previous_id,
                    "active_task_id": target, "snapshot": payload, "sha256": row["snapshot_sha256"]}

    def get_task(self, session_id: str, task_id: str) -> dict[str, Any]:
        sid, tid = self._validate_ids(session_id, task_id)
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM focus_tasks WHERE session_id=? AND task_id=?", (sid, tid)).fetchone()
        if row is None:
            raise ContextFocusStoreError("Task snapshot was not found", "task_not_found", 404)
        raw = str(row["snapshot_json"]).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row["snapshot_sha256"]:
            raise ContextFocusStoreError("Stored task snapshot failed SHA-256 verification", "snapshot_integrity_failure", 500)
        return {"task_id": tid, "state": row["state"], "sha256": digest,
                "size_bytes": int(row["size_bytes"]), "snapshot": json.loads(raw.decode("utf-8"))}

    def list_tasks(self, session_id: str) -> list[dict[str, Any]]:
        sid, _ = self._validate_ids(session_id)
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT task_id,state,objective,snapshot_sha256,size_bytes,transcript_count,created_at,updated_at "
                "FROM focus_tasks WHERE session_id=? AND state<>'legacy_archive' ORDER BY updated_at DESC", (sid,)
            ).fetchall()
        return [{"task_id": row["task_id"], "state": row["state"], "objective": row["objective"],
                 "sha256": row["snapshot_sha256"], "size_bytes": int(row["size_bytes"]),
                 "transcript_count": int(row["transcript_count"]), "created_at": row["created_at"],
                 "updated_at": row["updated_at"]} for row in rows]

    def status(self, session_id: str) -> dict[str, Any]:
        sid, _ = self._validate_ids(session_id)
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM focus_sessions WHERE session_id=?", (sid,)).fetchone()
        tasks = self.list_tasks(sid)
        if row is None:
            return {"session_id": sid, "mode": "disabled", "active_task_id": "", "offloaded_count": 0,
                    "stored_task_count": 0, "tasks": []}
        try:
            manifest = json.loads(row["manifest_json"] or "[]")
        except (TypeError, json.JSONDecodeError):
            manifest = []
        return {"session_id": sid, "mode": row["mode"],
                "activation_threshold_percent": int(row["activation_threshold_percent"]),
                "min_tasks": int(row["min_tasks"]), "active_task_id": row["active_task_id"],
                "offloaded_count": sum(1 for task in tasks if task["state"] == "offloaded"),
                "stored_task_count": len(tasks), "tasks": tasks, "manifest": manifest, "updated_at": row["updated_at"]}

    def update_manifest(self, session_id: str, manifest: list[Mapping[str, Any]], active_task_id: str = "") -> dict[str, Any]:
        sid, _ = self._validate_ids(session_id)
        if not isinstance(manifest, list) or len(manifest) > 512:
            raise ContextFocusStoreError("Task manifest must be an array of at most 512 entries", "invalid_manifest")
        encoded = _canonical_json([dict(item) for item in manifest if isinstance(item, Mapping)])
        now = time.time()
        with self._connection() as conn:
            self._ensure_session(conn, sid, now)
            conn.execute("UPDATE focus_sessions SET manifest_json=?, active_task_id=?, updated_at=? WHERE session_id=?",
                         (encoded, str(active_task_id or ""), now, sid))
        return self.status(sid)

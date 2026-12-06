"""Backend-owned, durable context-compaction operation journal.

The browser owns interactive generation. This manager owns only a submitted
maintenance/compaction operation, so a browser disconnect does not kill work.
Results remain available until the browser has stored and verified its local
checkpoint and acknowledges the result.

This module deliberately knows nothing about KoboldCpp, Lite, MCP, or a
particular persistence provider. The caller supplies a runner that acquires the
model lock and invokes the existing compaction pipeline.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional


class JobError(RuntimeError):
    def __init__(self, message: str, code: str = "maintenance_job_error", status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class JobCancelled(RuntimeError):
    pass


Runner = Callable[[threading.Event, Callable[[dict[str, Any]], None]], dict[str, Any]]


class ContextManagementJobs:
    """SQLite-backed idempotent operation manager.

    One job per (session_id, maintenance_ticket). Jobs run in daemon threads.
    On process restart, in-flight work is marked interrupted: Python threads and
    native model calls cannot be resumed safely across a process restart. A
    successful result is durable until explicit acknowledgement.
    """

    ACTIVE_STATES = {"queued", "running", "cancel_requested"}
    TERMINAL_STATES = {"succeeded", "failed", "cancelled", "interrupted", "acknowledged"}

    def __init__(self, db_path: Optional[str | os.PathLike[str]] = None, poll_after_ms: int = 1000):
        if db_path is None:
            configured = os.environ.get("KOBOLDCPP_CONTEXT_JOBS_DB", "").strip()
            if configured:
                db_path = configured
            else:
                db_path = Path.home() / ".koboldcpp" / "context_maintenance_jobs.sqlite3"
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.poll_after_ms = max(250, int(poll_after_ms))
        self._lock = threading.RLock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def _db(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize(self) -> None:
        with self._db() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS maintenance_jobs (
                    operation_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    ticket TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT,
                    result_sha256 TEXT,
                    error TEXT,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    acknowledged_at REAL,
                    UNIQUE(session_id, ticket)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_maintenance_jobs_session ON maintenance_jobs(session_id, created_at)")
            # A process restart terminates all in-memory runners. Do not claim the
            # job is still running, and do not discard any successfully stored result.
            now = time.time()
            conn.execute(
                "UPDATE maintenance_jobs SET status='interrupted', error=COALESCE(error, 'Backend process restarted while operation was active'), updated_at=? WHERE status IN ('queued','running','cancel_requested')",
                (now,),
            )

    @staticmethod
    def _decode(row: sqlite3.Row, include_result: bool = True) -> dict[str, Any]:
        progress = {}
        try:
            progress = json.loads(row["progress_json"] or "{}")
        except (TypeError, ValueError):
            progress = {"warning": "Progress record could not be decoded"}
        result = None
        if include_result and row["result_json"]:
            try:
                result = json.loads(row["result_json"])
            except (TypeError, ValueError):
                result = None
        return {
            "operation_id": row["operation_id"],
            "session_id": row["session_id"],
            "ticket": row["ticket"],
            "status": row["status"],
            "progress": progress,
            "result": result,
            "checkpoint_sha256": row["result_sha256"],
            "error": row["error"],
            "cancel_requested": bool(row["cancel_requested"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "acknowledged_at": row["acknowledged_at"],
            "poll_after_ms": 1000,
        }

    def _row(self, operation_id: str) -> sqlite3.Row:
        with self._db() as conn:
            row = conn.execute("SELECT * FROM maintenance_jobs WHERE operation_id=?", (operation_id,)).fetchone()
        if row is None:
            raise JobError("Unknown maintenance operation", "operation_not_found", 404)
        return row

    def _verify_owner(self, operation_id: str, session_id: str) -> sqlite3.Row:
        if not session_id:
            raise JobError("X-KoboldCpp-Session-ID is required", "missing_session_id", 400)
        row = self._row(operation_id)
        if row["session_id"] != session_id:
            raise JobError("Maintenance operation belongs to another session", "operation_session_mismatch", 403)
        return row

    def submit(self, session_id: str, ticket: str, runner: Runner) -> dict[str, Any]:
        if not session_id or not ticket:
            raise JobError("A session ID and maintenance ticket are required", "missing_operation_identity", 400)
        now = time.time()
        operation_id = "acm_" + uuid.uuid4().hex
        created = False
        with self._lock, self._db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM maintenance_jobs WHERE session_id=? AND ticket=?",
                (session_id, ticket),
            ).fetchone()
            if existing is not None:
                return {"status": "accepted", "operation_id": existing["operation_id"], "progress": json.loads(existing["progress_json"] or "{}"), "poll_after_ms": self.poll_after_ms, "deduplicated": True, "existing_status": existing["status"]}
            conn.execute(
                "INSERT INTO maintenance_jobs(operation_id,session_id,ticket,status,progress_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                (operation_id, session_id, ticket, "queued", json.dumps({"phase": "queued", "completed_model_calls": 0}), now, now),
            )
            created = True
        if created:
            cancel_event = threading.Event()
            with self._lock:
                self._cancel_events[operation_id] = cancel_event
            worker = threading.Thread(
                target=self._run,
                args=(operation_id, runner, cancel_event),
                name="ACM-" + operation_id[-10:],
                daemon=True,
            )
            with self._lock:
                self._threads[operation_id] = worker
            worker.start()
        return {
            "status": "accepted",
            "operation_id": operation_id,
            "progress": {"phase": "queued", "completed_model_calls": 0},
            "poll_after_ms": self.poll_after_ms,
            "deduplicated": False,
        }

    def _write_progress(self, operation_id: str, progress: dict[str, Any]) -> None:
        safe = dict(progress)
        now = time.time()
        with self._db() as conn:
            conn.execute(
                "UPDATE maintenance_jobs SET progress_json=?, updated_at=? WHERE operation_id=? AND status IN ('queued','running','cancel_requested')",
                (json.dumps(safe, ensure_ascii=False, separators=(",", ":")), now, operation_id),
            )

    def _run(self, operation_id: str, runner: Runner, cancel_event: threading.Event) -> None:
        now = time.time()
        with self._db() as conn:
            conn.execute("UPDATE maintenance_jobs SET status='running', progress_json=?, updated_at=? WHERE operation_id=? AND status='queued'", (json.dumps({"phase": "starting", "completed_model_calls": 0}), now, operation_id))

        def report(progress: dict[str, Any]) -> None:
            self._write_progress(operation_id, progress)

        try:
            if cancel_event.is_set():
                raise JobCancelled("Operation cancelled before execution")
            result = runner(cancel_event, report)
            if cancel_event.is_set():
                raise JobCancelled("Operation cancelled at a safe boundary")
            if not isinstance(result, dict) or not isinstance(result.get("compacted_state"), dict):
                raise JobError("Compaction runner did not return a structured compacted_state", "invalid_job_result", 500)
            result_json = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
            digest = str(result.get("checkpoint_sha256") or "").strip()
            import hashlib
            calculated_digest = hashlib.sha256(json.dumps(result["compacted_state"], ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
            if digest and digest != calculated_digest:
                raise JobError("Compaction result checkpoint digest did not match its compacted state", "result_digest_mismatch", 500)
            if not digest:
                digest = calculated_digest
                result["checkpoint_sha256"] = digest
                result_json = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
            with self._db() as conn:
                conn.execute(
                    "UPDATE maintenance_jobs SET status='succeeded', result_json=?, result_sha256=?, error=NULL, progress_json=?, updated_at=? WHERE operation_id=?",
                    (result_json, digest, json.dumps({"phase": "succeeded", "completed": True}), time.time(), operation_id),
                )
        except JobCancelled as exc:
            with self._db() as conn:
                conn.execute("UPDATE maintenance_jobs SET status='cancelled', error=?, progress_json=?, updated_at=? WHERE operation_id=?", (str(exc), json.dumps({"phase": "cancelled", "completed": False}), time.time(), operation_id))
        except Exception as exc:
            with self._db() as conn:
                conn.execute("UPDATE maintenance_jobs SET status='failed', error=?, progress_json=?, updated_at=? WHERE operation_id=?", (str(exc), json.dumps({"phase": "failed", "completed": False}), time.time(), operation_id))
        finally:
            with self._lock:
                self._cancel_events.pop(operation_id, None)
                self._threads.pop(operation_id, None)

    def wait_for_idle(self, timeout: float = 5.0) -> None:
        """Testing/shutdown helper: wait for currently known workers to finish."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._lock:
            workers = list(self._threads.values())
        for worker in workers:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            worker.join(remaining)

    def get(self, operation_id: str, session_id: str) -> dict[str, Any]:
        row = self._verify_owner(operation_id, session_id)
        result = self._decode(row, include_result=True)
        result["poll_after_ms"] = self.poll_after_ms
        return result

    def request_cancel(self, operation_id: str, session_id: str) -> dict[str, Any]:
        row = self._verify_owner(operation_id, session_id)
        status = row["status"]
        if status in {"succeeded", "failed", "cancelled", "interrupted", "acknowledged"}:
            return {"operation_id": operation_id, "status": status, "cancel_requested": False, "already_terminal": True}
        with self._lock:
            event = self._cancel_events.get(operation_id)
            if event is not None:
                event.set()
        with self._db() as conn:
            conn.execute("UPDATE maintenance_jobs SET status='cancel_requested', cancel_requested=1, updated_at=? WHERE operation_id=? AND status IN ('queued','running','cancel_requested')", (time.time(), operation_id))
        return {"operation_id": operation_id, "status": "cancel_requested", "cancel_requested": True, "already_terminal": False}

    def acknowledge(self, operation_id: str, session_id: str, checkpoint_sha256: str, ticket: Optional[str] = None) -> dict[str, Any]:
        row = self._verify_owner(operation_id, session_id)
        if ticket and row["ticket"] != ticket:
            raise JobError("Maintenance ticket does not match operation", "operation_ticket_mismatch", 403)
        if row["status"] == "acknowledged":
            return {"operation_id": operation_id, "status": "acknowledged", "already_acknowledged": True}
        if row["status"] != "succeeded":
            raise JobError("Only a successful operation can be acknowledged", "operation_not_succeeded", 409)
        if not checkpoint_sha256 or checkpoint_sha256 != row["result_sha256"]:
            raise JobError("Checkpoint digest does not match the stored compaction result", "checkpoint_digest_mismatch", 409)
        with self._db() as conn:
            conn.execute(
                "UPDATE maintenance_jobs SET status='acknowledged', result_json=NULL, acknowledged_at=?, updated_at=? WHERE operation_id=? AND status='succeeded'",
                (time.time(), time.time(), operation_id),
            )
        return {"operation_id": operation_id, "status": "acknowledged", "already_acknowledged": False}

    def list_session(self, session_id: str, include_results: bool = False) -> list[dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute("SELECT * FROM maintenance_jobs WHERE session_id=? ORDER BY created_at DESC", (session_id,)).fetchall()
        return [self._decode(row, include_result=include_results) for row in rows]

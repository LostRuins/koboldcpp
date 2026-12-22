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


Runner = Callable[..., dict[str, Any]]


class MaintenanceArtifactStore:
    """Operation-scoped, integrity-checked MAP/REDUCE artifact store."""

    def __init__(self, manager: "ContextManagementJobs", artifact_namespace: str):
        self._manager = manager
        self.artifact_namespace = artifact_namespace

    def get_artifact(self, artifact_key: str, input_sha256: str) -> Optional[dict[str, Any]]:
        return self._manager.get_artifact(self.artifact_namespace, artifact_key, input_sha256)

    def save_artifact(
        self, artifact_key: str, stage: str, input_sha256: str, artifact: dict[str, Any]
    ) -> dict[str, Any]:
        return self._manager.save_artifact(
            self.artifact_namespace, artifact_key, stage, input_sha256, artifact
        )

    def stats(self) -> dict[str, int]:
        return self._manager.artifact_stats(self.artifact_namespace)


class ContextManagementJobs:
    """SQLite-backed idempotent operation manager.

    One job per (session_id, maintenance_ticket). Jobs run in daemon threads.
    On process restart, in-flight work is marked interrupted: Python threads and
    native model calls cannot be resumed safely across a process restart. A
    successful result is durable until explicit acknowledgement.
    """

    # Storage ceilings bound growth without evicting checkpoints that may still
    # be needed to resume a failed/interrupted operation. When a quota is full,
    # a new artifact is rejected rather than deleting a recovery point.
    MAX_ARTIFACT_BYTES = 8 * 1024 * 1024
    MAX_NAMESPACE_ARTIFACT_BYTES = 128 * 1024 * 1024
    MAX_TOTAL_ARTIFACT_BYTES = 512 * 1024 * 1024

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

    @staticmethod
    def _environment_artifact_policy() -> dict[str, Any]:
        """Read startup defaults only; persisted global settings take precedence."""
        try:
            retention = int(os.environ.get(
                "KOBOLDCPP_CONTEXT_ARTIFACT_RETENTION_SECONDS",
                str(30 * 24 * 60 * 60),
            ))
        except (TypeError, ValueError):
            retention = 30 * 24 * 60 * 60
        mode = str(os.environ.get("KOBOLDCPP_CONTEXT_ARTIFACT_LIFECYCLE_MODE", "mark_stale")).strip().lower()
        if mode not in {"disabled", "mark_stale", "delete"}:
            mode = "mark_stale"
        return {
            "stale_after_seconds": max(24 * 60 * 60, retention),
            "lifecycle_mode": mode,
        }

    def _read_artifact_policy(self, conn: sqlite3.Connection) -> dict[str, Any]:
        row = conn.execute(
            "SELECT stale_after_seconds,lifecycle_mode,updated_at FROM maintenance_artifact_policy WHERE id=1"
        ).fetchone()
        if row is None:
            defaults = self._environment_artifact_policy()
            now = time.time()
            conn.execute(
                "INSERT INTO maintenance_artifact_policy(id,stale_after_seconds,lifecycle_mode,updated_at) VALUES(1,?,?,?)",
                (defaults["stale_after_seconds"], defaults["lifecycle_mode"], now),
            )
            return {**defaults, "updated_at": now}
        mode = str(row["lifecycle_mode"] or "").strip().lower()
        if mode not in {"disabled", "mark_stale", "delete"}:
            # Fail closed to the non-destructive behavior if a stored policy is
            # malformed or was written by an incompatible older build.
            mode = "mark_stale"
            conn.execute(
                "UPDATE maintenance_artifact_policy SET lifecycle_mode=?,updated_at=? WHERE id=1",
                (mode, time.time()),
            )
        return {
            "stale_after_seconds": max(24 * 60 * 60, int(row["stale_after_seconds"])),
            "lifecycle_mode": mode,
            "updated_at": float(row["updated_at"]),
        }

    def get_artifact_policy(self) -> dict[str, Any]:
        with self._db() as conn:
            policy = self._read_artifact_policy(conn)
            stats = self._artifact_global_stats(conn)
        policy["retention_days"] = max(1, int(round(policy["stale_after_seconds"] / 86400)))
        policy["policy_scope"] = "backend_global"
        policy["artifacts"] = stats
        policy["non_destructive"] = policy["lifecycle_mode"] != "delete"
        return policy

    def set_artifact_policy(
        self, *, retention_days: int, lifecycle_mode: str
    ) -> dict[str, Any]:
        try:
            days = int(retention_days)
        except (TypeError, ValueError) as exc:
            raise JobError("Artifact age threshold must be a whole number of days", "artifact_policy_invalid", 400) from exc
        if days < 1 or days > 36500:
            raise JobError("Artifact age threshold must be between 1 and 36,500 days", "artifact_policy_invalid", 400)
        mode = str(lifecycle_mode or "").strip().lower()
        if mode not in {"disabled", "mark_stale", "delete"}:
            raise JobError("Artifact lifecycle mode must be disabled, mark_stale, or delete", "artifact_policy_invalid", 400)
        now = time.time()
        with self._db() as conn:
            conn.execute(
                "INSERT INTO maintenance_artifact_policy(id,stale_after_seconds,lifecycle_mode,updated_at) VALUES(1,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET stale_after_seconds=excluded.stale_after_seconds, "
                "lifecycle_mode=excluded.lifecycle_mode,updated_at=excluded.updated_at",
                (days * 86400, mode, now),
            )
            affected = self._apply_artifact_lifecycle(conn)
            policy = self._read_artifact_policy(conn)
            stats = self._artifact_global_stats(conn)
        return {
            **policy,
            "policy_scope": "backend_global",
            "retention_days": days,
            "artifacts": stats,
            "lifecycle_result": affected,
            "non_destructive": mode != "delete",
        }

    def run_artifact_lifecycle(self) -> dict[str, Any]:
        with self._db() as conn:
            result = self._apply_artifact_lifecycle(conn)
            policy = self._read_artifact_policy(conn)
            stats = self._artifact_global_stats(conn)
        policy["retention_days"] = max(1, int(round(policy["stale_after_seconds"] / 86400)))
        policy["policy_scope"] = "backend_global"
        policy["non_destructive"] = policy["lifecycle_mode"] != "delete"
        return {"policy": policy, "result": result, "artifacts": stats}

    def _artifact_global_stats(self, conn: sqlite3.Connection) -> dict[str, int]:
        row = conn.execute(
            "SELECT COUNT(*) AS total, SUM(CASE WHEN stale=0 THEN 1 ELSE 0 END) AS fresh, "
            "SUM(CASE WHEN stale=1 THEN 1 ELSE 0 END) AS stale, "
            "COALESCE(SUM(LENGTH(CAST(artifact_json AS BLOB))),0) AS bytes FROM maintenance_artifacts"
        ).fetchone()
        return {
            "total": int(row["total"] or 0),
            "fresh": int(row["fresh"] or 0),
            "stale": int(row["stale"] or 0),
            "bytes": int(row["bytes"] or 0),
        }

    def _apply_artifact_lifecycle(self, conn: sqlite3.Connection) -> dict[str, int | str]:
        """Apply the global policy. Marking stale is the safe default; deletion is opt-in."""
        policy = self._read_artifact_policy(conn)
        mode = policy["lifecycle_mode"]
        if mode == "disabled":
            return {"mode": mode, "marked_stale": 0, "deleted": 0}
        now = time.time()
        cutoff = now - int(policy["stale_after_seconds"])
        protected = (
            "NOT EXISTS (SELECT 1 FROM maintenance_jobs WHERE "
            "maintenance_jobs.artifact_namespace = maintenance_artifacts.artifact_namespace "
            "AND maintenance_jobs.status IN ('queued','running','cancel_requested','succeeded','failed','interrupted') "
            "AND maintenance_jobs.updated_at >= ?)"
        )
        cursor = conn.execute(
            "UPDATE maintenance_artifacts SET stale=1,stale_at=COALESCE(stale_at,?) "
            "WHERE stale=0 AND updated_at < ? AND " + protected,
            (now, cutoff, cutoff),
        )
        marked = int(cursor.rowcount or 0)
        deleted = 0
        if mode == "delete":
            # This is deliberately the only automatic physical-delete path.
            # The UI requires explicit confirmation before enabling this mode.
            cursor = conn.execute(
                "DELETE FROM maintenance_artifacts WHERE stale=1 AND updated_at < ? AND " + protected,
                (cutoff, cutoff),
            )
            deleted = int(cursor.rowcount or 0)
        return {"mode": mode, "marked_stale": marked, "deleted": deleted}

    def _prune_expired_artifacts(self, conn: sqlite3.Connection) -> dict[str, int | str]:
        """Run age retention without bypassing the configured deletion policy.

        The default lifecycle only marks stale artifacts; physical deletion is
        still opt-in. Acknowledgement may release the operation result, but it
        must not delete a recovery point that a recent sibling operation can use.
        """
        return self._apply_artifact_lifecycle(conn)

    @staticmethod
    def _configured_storage_limit(name: str, default: int) -> int:
        """Return a configured byte ceiling without imposing another ceiling.

        An unset or malformed environment variable keeps the documented
        default.  An explicit value <= 0 disables this particular ceiling.
        Python integers are used directly; there is no implementation-defined
        minimum or maximum imposed on a positive configuration value.
        """
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            return default
        try:
            value = int(raw.strip())
        except (TypeError, ValueError):
            value = default
        return value

    @staticmethod
    def _artifact_json(row: sqlite3.Row, *, include_content: bool = False) -> dict[str, Any]:
        result = {
            "artifact_namespace": row["artifact_namespace"],
            "artifact_key": row["artifact_key"],
            "stage": row["stage"],
            "input_sha256": row["input_sha256"],
            "artifact_sha256": row["artifact_sha256"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "stale": bool(row["stale"]),
            "stale_at": row["stale_at"],
            "last_validated_at": row["last_validated_at"],
            "size_bytes": len(row["artifact_json"].encode("utf-8")),
        }
        if include_content:
            result["artifact"] = json.loads(row["artifact_json"])
        return result

    def list_artifacts(
        self, *, stale: Optional[bool] = None, namespace: str = "", stage: str = "",
        query: str = "", limit: int = 100
    ) -> dict[str, Any]:
        # The caller controls the result-page size.  Zero/negative means no
        # LIMIT clause; positive values are honored without an upper clamp.
        limit = int(limit)
        clauses: list[str] = []
        args: list[Any] = []
        if stale is not None:
            clauses.append("stale=?")
            args.append(1 if stale else 0)
        if namespace:
            clauses.append("artifact_namespace=?")
            args.append(namespace)
        if stage:
            clauses.append("stage=?")
            args.append(stage)
        if query:
            if len(query) > 500:
                raise JobError("Artifact search query cannot exceed 500 characters", "artifact_query_invalid", 400)
            clauses.append("(instr(artifact_key,?)>0 OR instr(artifact_json,?)>0)")
            args.extend([query, query])
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._db() as conn:
            statement = "SELECT * FROM maintenance_artifacts" + where + " ORDER BY updated_at DESC"
            if limit > 0:
                rows = conn.execute(statement + " LIMIT ?", (*args, limit)).fetchall()
            else:
                rows = conn.execute(statement, tuple(args)).fetchall()
            total = conn.execute("SELECT COUNT(*) FROM maintenance_artifacts" + where, tuple(args)).fetchone()[0]
        return {
            "items": [self._artifact_json(row) for row in rows],
            "total": int(total),
            "limit": limit,
            "unlimited": limit <= 0,
        }

    def read_artifact_record(self, artifact_namespace: str, artifact_key: str, input_sha256: str) -> dict[str, Any]:
        if not isinstance(input_sha256, str) or len(input_sha256) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in input_sha256):
            raise JobError("Compaction artifact input digest must be a 64-character SHA-256 hex value", "artifact_input_digest_invalid", 400)
        input_sha256 = input_sha256.lower()
        with self._db() as conn:
            row = conn.execute(
                "SELECT * FROM maintenance_artifacts WHERE artifact_namespace=? AND artifact_key=? AND input_sha256=?",
                (artifact_namespace, artifact_key, input_sha256),
            ).fetchone()
        if row is None:
            raise JobError("Compaction artifact was not found", "artifact_not_found", 404)
        self._verify_artifact_row(row)
        return self._artifact_json(row, include_content=True)

    @staticmethod
    def _verify_artifact_row(row: sqlite3.Row) -> dict[str, Any]:
        raw = row["artifact_json"]
        import hashlib
        actual = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if actual != row["artifact_sha256"]:
            raise JobError(
                f"Stored compaction artifact failed integrity verification: {row['artifact_key']}",
                "artifact_digest_mismatch",
                500,
            )
        try:
            value = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise JobError(
                f"Stored compaction artifact is not valid JSON: {row['artifact_key']}",
                "artifact_decode_failed",
                500,
            ) from exc
        if not isinstance(value, dict):
            raise JobError(
                f"Stored compaction artifact is not a JSON object: {row['artifact_key']}",
                "artifact_schema_invalid",
                500,
            )
        return value

    def refresh_artifact(
        self, artifact_namespace: str, artifact_key: str, current_input_sha256: str
    ) -> dict[str, Any]:
        """Refresh an unchanged version, or report that the source changed.

        A new source hash is never allowed to overwrite the old stale version.
        The caller can regenerate and save a new version under the new hash.
        """
        if not isinstance(current_input_sha256, str) or len(current_input_sha256) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in current_input_sha256):
            raise JobError("Current artifact input digest must be a 64-character SHA-256 hex value", "artifact_input_digest_invalid", 400)
        current_input_sha256 = current_input_sha256.lower()
        with self._db() as conn:
            row = conn.execute(
                "SELECT * FROM maintenance_artifacts WHERE artifact_namespace=? AND artifact_key=? AND input_sha256=?",
                (artifact_namespace, artifact_key, current_input_sha256),
            ).fetchone()
            if row is not None:
                self._verify_artifact_row(row)
                now = time.time()
                conn.execute(
                    "UPDATE maintenance_artifacts SET stale=0,stale_at=NULL,last_validated_at=?,updated_at=? "
                    "WHERE artifact_namespace=? AND artifact_key=? AND input_sha256=?",
                    (now, now, artifact_namespace, artifact_key, current_input_sha256),
                )
                refreshed = conn.execute(
                    "SELECT * FROM maintenance_artifacts WHERE artifact_namespace=? AND artifact_key=? AND input_sha256=?",
                    (artifact_namespace, artifact_key, current_input_sha256),
                ).fetchone()
                return {"status": "unchanged_marked_fresh", **self._artifact_json(refreshed, include_content=True)}
            versions = conn.execute(
                "SELECT input_sha256,stale,updated_at FROM maintenance_artifacts WHERE artifact_namespace=? AND artifact_key=? ORDER BY updated_at DESC",
                (artifact_namespace, artifact_key),
            ).fetchall()
        return {
            "status": "source_changed" if versions else "not_found",
            "artifact_namespace": artifact_namespace,
            "artifact_key": artifact_key,
            "current_input_sha256": current_input_sha256,
            "existing_versions": [dict(row) for row in versions],
            "next_step": "Regenerate and save a new artifact version using the current input SHA-256; prior versions remain available for extraction.",
        }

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
            job_columns = {row["name"] for row in conn.execute("PRAGMA table_info(maintenance_jobs)").fetchall()}
            if "artifact_namespace" not in job_columns:
                conn.execute("ALTER TABLE maintenance_jobs ADD COLUMN artifact_namespace TEXT NOT NULL DEFAULT ''")

            # Upgrade the original one-version-per-key table without discarding
            # data. Composite identity allows stale versions to remain extractable
            # after a refreshed artifact is generated from changed inputs.
            artifact_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='maintenance_artifacts'"
            ).fetchone() is not None
            if not artifact_exists:
                conn.execute("""
                    CREATE TABLE maintenance_artifacts (
                        artifact_namespace TEXT NOT NULL,
                        artifact_key TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        input_sha256 TEXT NOT NULL,
                        artifact_json TEXT NOT NULL,
                        artifact_sha256 TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        stale INTEGER NOT NULL DEFAULT 0,
                        stale_at REAL,
                        last_validated_at REAL,
                        PRIMARY KEY(artifact_namespace, artifact_key, input_sha256)
                    )
                """)
            else:
                artifact_columns = {row["name"] for row in conn.execute("PRAGMA table_info(maintenance_artifacts)").fetchall()}
                pk_columns = [row["name"] for row in sorted(
                    (row for row in conn.execute("PRAGMA table_info(maintenance_artifacts)").fetchall() if int(row["pk"] or 0) > 0),
                    key=lambda row: int(row["pk"]),
                )]
                if pk_columns != ["artifact_namespace", "artifact_key", "input_sha256"]:
                    conn.execute("DROP TABLE IF EXISTS maintenance_artifacts_v2")
                    conn.execute("""
                        CREATE TABLE maintenance_artifacts_v2 (
                            artifact_namespace TEXT NOT NULL,
                            artifact_key TEXT NOT NULL,
                            stage TEXT NOT NULL,
                            input_sha256 TEXT NOT NULL,
                            artifact_json TEXT NOT NULL,
                            artifact_sha256 TEXT NOT NULL,
                            created_at REAL NOT NULL,
                            updated_at REAL NOT NULL,
                            stale INTEGER NOT NULL DEFAULT 0,
                            stale_at REAL,
                            last_validated_at REAL,
                            PRIMARY KEY(artifact_namespace, artifact_key, input_sha256)
                        )
                    """)
                    stale_expr = "stale" if "stale" in artifact_columns else "0"
                    stale_at_expr = "stale_at" if "stale_at" in artifact_columns else "NULL"
                    validated_expr = "last_validated_at" if "last_validated_at" in artifact_columns else "NULL"
                    conn.execute(
                        "INSERT OR IGNORE INTO maintenance_artifacts_v2(artifact_namespace,artifact_key,stage,input_sha256,artifact_json,artifact_sha256,created_at,updated_at,stale,stale_at,last_validated_at) "
                        f"SELECT artifact_namespace,artifact_key,stage,input_sha256,artifact_json,artifact_sha256,created_at,updated_at,{stale_expr},{stale_at_expr},{validated_expr} FROM maintenance_artifacts"
                    )
                    conn.execute("DROP TABLE maintenance_artifacts")
                    conn.execute("ALTER TABLE maintenance_artifacts_v2 RENAME TO maintenance_artifacts")
                else:
                    if "stale" not in artifact_columns:
                        conn.execute("ALTER TABLE maintenance_artifacts ADD COLUMN stale INTEGER NOT NULL DEFAULT 0")
                    if "stale_at" not in artifact_columns:
                        conn.execute("ALTER TABLE maintenance_artifacts ADD COLUMN stale_at REAL")
                    if "last_validated_at" not in artifact_columns:
                        conn.execute("ALTER TABLE maintenance_artifacts ADD COLUMN last_validated_at REAL")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_maintenance_artifacts_namespace ON maintenance_artifacts(artifact_namespace, stage, stale)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_maintenance_artifacts_age ON maintenance_artifacts(stale, updated_at)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS maintenance_artifact_policy (
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    stale_after_seconds INTEGER NOT NULL,
                    lifecycle_mode TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            self._read_artifact_policy(conn)
            self._apply_artifact_lifecycle(conn)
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

    def submit(
        self, session_id: str, ticket: str, runner: Runner, *, artifact_namespace: str = ""
    ) -> dict[str, Any]:
        if not session_id or not ticket:
            raise JobError("A session ID and maintenance ticket are required", "missing_operation_identity", 400)
        now = time.time()
        artifact_namespace = str(artifact_namespace or "").strip()
        operation_id = "acm_" + uuid.uuid4().hex
        schedule = False
        resumed = False
        response_progress: dict[str, Any] = {"phase": "queued", "completed_model_calls": 0}
        with self._lock, self._db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            # Reconcile age-based artifact status during normal maintenance use
            # as well as backend startup and explicit policy application.
            self._apply_artifact_lifecycle(conn)
            existing = conn.execute(
                "SELECT * FROM maintenance_jobs WHERE session_id=? AND ticket=?",
                (session_id, ticket),
            ).fetchone()
            if existing is not None:
                operation_id = existing["operation_id"]
                existing_status = existing["status"]
                if existing_status in {"failed", "interrupted"}:
                    old_namespace = str(existing["artifact_namespace"] or "").strip()
                    if old_namespace and artifact_namespace and old_namespace != artifact_namespace:
                        raise JobError(
                            "The same maintenance ticket was resubmitted with a different snapshot/model namespace; "
                            "start a new maintenance ticket instead of reusing this operation ID.",
                            "operation_snapshot_mismatch",
                            409,
                        )
                    # Explicit resubmission of the same session/ticket resumes the
                    # same durable operation. Previously verified artifacts remain
                    # in maintenance_artifacts and are reused by the compactor.
                    try:
                        response_progress = json.loads(existing["progress_json"] or "{}")
                    except (TypeError, ValueError):
                        response_progress = {}
                    if not isinstance(response_progress, dict):
                        response_progress = {}
                    response_progress.update({"phase": "resuming", "completed_model_calls": 0, "active_model_call": None})
                    conn.execute(
                        "UPDATE maintenance_jobs SET status='queued', result_json=NULL, result_sha256=NULL, "
                        "error=NULL, cancel_requested=0, artifact_namespace=COALESCE(NULLIF(?,''),artifact_namespace), "
                        "progress_json=?, updated_at=? WHERE operation_id=? AND status IN ('failed','interrupted')",
                        (artifact_namespace, json.dumps(response_progress, ensure_ascii=False, separators=(",", ":")), now, operation_id),
                    )
                    schedule = True
                    resumed = True
                else:
                    return {
                        "status": "accepted",
                        "operation_id": operation_id,
                        "progress": json.loads(existing["progress_json"] or "{}"),
                        "poll_after_ms": self.poll_after_ms,
                        "deduplicated": True,
                        "existing_status": existing_status,
                    }
            else:
                conn.execute(
                    "INSERT INTO maintenance_jobs(operation_id,session_id,ticket,status,progress_json,created_at,updated_at,artifact_namespace) VALUES(?,?,?,?,?,?,?,?)",
                    (operation_id, session_id, ticket, "queued", json.dumps({"phase": "queued", "completed_model_calls": 0}), now, now, artifact_namespace),
                )
                schedule = True
        if schedule:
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
            "progress": {"phase": "resuming" if resumed else "queued", "completed_model_calls": 0},
            "poll_after_ms": self.poll_after_ms,
            "deduplicated": not resumed and not schedule,
            "resumed": resumed,
        }

    def _write_progress(self, operation_id: str, progress: dict[str, Any]) -> None:
        safe = dict(progress)
        now = time.time()
        with self._db() as conn:
            row = conn.execute(
                "SELECT progress_json FROM maintenance_jobs WHERE operation_id=? AND status IN ('queued','running','cancel_requested')",
                (operation_id,),
            ).fetchone()
            if row is None:
                return
            try:
                merged = json.loads(row["progress_json"] or "{}")
            except (TypeError, ValueError):
                merged = {}
            if not isinstance(merged, dict):
                merged = {}
            merged.update(safe)
            conn.execute(
                "UPDATE maintenance_jobs SET progress_json=?, updated_at=? WHERE operation_id=? AND status IN ('queued','running','cancel_requested')",
                (json.dumps(merged, ensure_ascii=False, separators=(",", ":")), now, operation_id),
            )

    def _set_terminal_state(
        self,
        operation_id: str,
        status: str,
        *,
        error: Optional[str] = None,
        progress: Optional[dict[str, Any]] = None,
        result_json: Optional[str] = None,
        result_sha256: Optional[str] = None,
    ) -> None:
        """Commit terminal status while retaining the last useful stage progress."""
        updates = dict(progress or {})
        now = time.time()
        with self._db() as conn:
            row = conn.execute(
                "SELECT progress_json FROM maintenance_jobs WHERE operation_id=?",
                (operation_id,),
            ).fetchone()
            merged: dict[str, Any] = {}
            if row is not None:
                try:
                    decoded = json.loads(row["progress_json"] or "{}")
                    if isinstance(decoded, dict):
                        merged.update(decoded)
                except (TypeError, ValueError):
                    merged["progress_warning"] = "Previous progress record could not be decoded"
            merged.update(updates)
            conn.execute(
                "UPDATE maintenance_jobs SET status=?, result_json=?, result_sha256=?, error=?, progress_json=?, updated_at=? WHERE operation_id=?",
                (
                    status, result_json, result_sha256, error,
                    json.dumps(merged, ensure_ascii=False, separators=(",", ":")),
                    now, operation_id,
                ),
            )

    def artifact_store(self, operation_id: str) -> MaintenanceArtifactStore:
        row = self._row(operation_id)
        namespace = str(row["artifact_namespace"] or "").strip()
        if not namespace:
            namespace = "operation:" + operation_id
        return MaintenanceArtifactStore(self, namespace)

    def get_artifact(
        self, artifact_namespace: str, artifact_key: str, input_sha256: str
    ) -> Optional[dict[str, Any]]:
        if not isinstance(input_sha256, str) or len(input_sha256) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in input_sha256):
            raise JobError("Compaction artifact input digest must be a 64-character SHA-256 hex value", "artifact_input_digest_invalid", 400)
        input_sha256 = input_sha256.lower()
        with self._db() as conn:
            row = conn.execute(
                "SELECT * FROM maintenance_artifacts "
                "WHERE artifact_namespace=? AND artifact_key=? AND input_sha256=?",
                (artifact_namespace, artifact_key, input_sha256),
            ).fetchone()
            if row is None:
                return None
            value = self._verify_artifact_row(row)
            if bool(row["stale"]):
                # Exact input hash equality proves the source is unchanged. Reuse
                # is therefore also a safe refresh operation for this version.
                now = time.time()
                conn.execute(
                    "UPDATE maintenance_artifacts SET stale=0,stale_at=NULL,last_validated_at=?,updated_at=? "
                    "WHERE artifact_namespace=? AND artifact_key=? AND input_sha256=?",
                    (now, now, artifact_namespace, artifact_key, input_sha256),
                )
        return value

    def save_artifact(
        self,
        artifact_namespace: str,
        artifact_key: str,
        stage: str,
        input_sha256: str,
        artifact: dict[str, Any],
    ) -> dict[str, Any]:
        if not artifact_namespace or len(artifact_namespace) > 240:
            raise JobError("Compaction artifact namespace must contain 1-240 characters", "artifact_namespace_invalid", 400)
        if not artifact_key or len(artifact_key) > 240:
            raise JobError("Compaction artifact key is invalid", "artifact_key_invalid", 400)
        if stage not in {"map", "reduce", "continuity"}:
            raise JobError("Compaction artifact stage must be map, reduce, or continuity", "artifact_stage_invalid", 400)
        if not isinstance(input_sha256, str) or len(input_sha256) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in input_sha256):
            raise JobError("Compaction artifact input digest must be a 64-character SHA-256 hex value", "artifact_input_digest_invalid", 400)
        input_sha256 = input_sha256.lower()
        if not isinstance(artifact, dict):
            raise JobError("Compaction artifact must be a JSON object", "artifact_schema_invalid", 400)
        raw = json.dumps(artifact, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        raw_bytes = raw.encode("utf-8")
        artifact_size = len(raw_bytes)
        max_artifact = self._configured_storage_limit(
            "KOBOLDCPP_CONTEXT_ARTIFACT_MAX_BYTES", self.MAX_ARTIFACT_BYTES
        )
        max_namespace = self._configured_storage_limit(
            "KOBOLDCPP_CONTEXT_ARTIFACT_MAX_NAMESPACE_BYTES", self.MAX_NAMESPACE_ARTIFACT_BYTES
        )
        max_total = self._configured_storage_limit(
            "KOBOLDCPP_CONTEXT_ARTIFACT_MAX_TOTAL_BYTES", self.MAX_TOTAL_ARTIFACT_BYTES
        )
        if max_artifact > 0 and artifact_size > max_artifact:
            raise JobError(
                f"Compaction artifact exceeds the configured per-artifact limit ({max_artifact:,} bytes)",
                "artifact_too_large", 413,
            )
        import hashlib
        digest = hashlib.sha256(raw_bytes).hexdigest()
        now = time.time()
        with self._db() as conn:
            # Apply the configured age policy before checking storage ceilings.
            # In default mark_stale mode this never physically deletes data.
            self._apply_artifact_lifecycle(conn)
            existing = conn.execute(
                "SELECT LENGTH(CAST(artifact_json AS BLOB)) AS bytes FROM maintenance_artifacts "
                "WHERE artifact_namespace=? AND artifact_key=? AND input_sha256=?",
                (artifact_namespace, artifact_key, input_sha256),
            ).fetchone()
            replaced_bytes = int(existing["bytes"] or 0) if existing else 0
            namespace_row = conn.execute(
                "SELECT COALESCE(SUM(LENGTH(CAST(artifact_json AS BLOB))),0) AS bytes "
                "FROM maintenance_artifacts WHERE artifact_namespace=?",
                (artifact_namespace,),
            ).fetchone()
            total_row = conn.execute(
                "SELECT COALESCE(SUM(LENGTH(CAST(artifact_json AS BLOB))),0) AS bytes "
                "FROM maintenance_artifacts"
            ).fetchone()
            namespace_bytes = max(0, int(namespace_row["bytes"] or 0) - replaced_bytes)
            total_bytes = max(0, int(total_row["bytes"] or 0) - replaced_bytes)
            if max_namespace > 0 and namespace_bytes + artifact_size > max_namespace:
                raise JobError(
                    "Compaction checkpoint namespace is at its storage limit "
                    f"({max_namespace:,} bytes). Existing recovery artifacts were retained; "
                    "start a new maintenance ticket or adjust KOBOLDCPP_CONTEXT_ARTIFACT_MAX_NAMESPACE_BYTES.",
                    "artifact_namespace_quota_exceeded", 413,
                )
            if max_total > 0 and total_bytes + artifact_size > max_total:
                raise JobError(
                    "Compaction checkpoint store is at its global storage limit "
                    f"({max_total:,} bytes). Existing recovery artifacts were retained; "
                    "review artifact retention or adjust KOBOLDCPP_CONTEXT_ARTIFACT_MAX_TOTAL_BYTES.",
                    "artifact_store_quota_exceeded", 413,
                )
            # Any prior version with this logical key becomes stale but remains
            # available by its original input hash for model extraction.
            conn.execute(
                "UPDATE maintenance_artifacts SET stale=1,stale_at=COALESCE(stale_at,?) "
                "WHERE artifact_namespace=? AND artifact_key=? AND input_sha256<>?",
                (now, artifact_namespace, artifact_key, input_sha256),
            )
            conn.execute(
                "INSERT INTO maintenance_artifacts(artifact_namespace,artifact_key,stage,input_sha256,artifact_json,artifact_sha256,created_at,updated_at,stale,stale_at,last_validated_at) "
                "VALUES(?,?,?,?,?,?,?, ?,0,NULL,?) ON CONFLICT(artifact_namespace,artifact_key,input_sha256) DO UPDATE SET "
                "stage=excluded.stage,artifact_json=excluded.artifact_json,artifact_sha256=excluded.artifact_sha256,"
                "updated_at=excluded.updated_at,stale=0,stale_at=NULL,last_validated_at=excluded.last_validated_at",
                (artifact_namespace, artifact_key, stage, input_sha256, raw, digest, now, now, now),
            )
        readback = self.get_artifact(artifact_namespace, artifact_key, input_sha256)
        if readback != artifact:
            raise JobError(
                f"Compaction artifact failed read-back verification: {artifact_key}",
                "artifact_readback_mismatch",
                500,
            )
        return {"artifact_key": artifact_key, "stage": stage, "input_sha256": input_sha256, "artifact_sha256": digest}

    def artifact_stats(self, artifact_namespace: str) -> dict[str, int]:
        with self._db() as conn:
            rows = conn.execute(
                "SELECT stage,stale,COUNT(*) AS count, "
                "COALESCE(SUM(LENGTH(CAST(artifact_json AS BLOB))),0) AS bytes "
                "FROM maintenance_artifacts WHERE artifact_namespace=? GROUP BY stage,stale",
                (artifact_namespace,),
            ).fetchall()
        result = {"map": 0, "reduce": 0, "continuity": 0, "total": 0, "stale": 0, "fresh": 0, "bytes": 0}
        for row in rows:
            stage = str(row["stage"])
            count = int(row["count"])
            result["bytes"] += int(row["bytes"] or 0)
            if stage in {"map", "reduce", "continuity"} and not bool(row["stale"]):
                result[stage] += count
            result["total"] += count
            result["stale" if bool(row["stale"]) else "fresh"] += count
        return result

    def _run(self, operation_id: str, runner: Runner, cancel_event: threading.Event) -> None:
        now = time.time()
        with self._db() as conn:
            conn.execute("UPDATE maintenance_jobs SET status='running', updated_at=? WHERE operation_id=? AND status='queued'", (now, operation_id))
        # Preserve last durable stage counters when resuming a failed job. The
        # fresh run resets only live-call counters, not MAP/REDUCE checkpoints.
        self._write_progress(operation_id, {
            "phase": "starting", "completed_model_calls": 0, "active_model_call": None,
        })

        def report(progress: dict[str, Any]) -> None:
            self._write_progress(operation_id, progress)

        try:
            if cancel_event.is_set():
                raise JobCancelled("Operation cancelled before execution")
            try:
                import inspect
                runner_parameters = inspect.signature(runner).parameters.values()
                runner_accepts_artifacts = any(
                    parameter.name == "artifact_store" or parameter.kind is inspect.Parameter.VAR_KEYWORD
                    for parameter in runner_parameters
                )
            except (TypeError, ValueError):
                runner_accepts_artifacts = False
            if runner_accepts_artifacts:
                result = runner(cancel_event, report, artifact_store=self.artifact_store(operation_id))
            else:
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
            self._set_terminal_state(
                operation_id, "succeeded", progress={"phase": "succeeded", "completed": True},
                result_json=result_json, result_sha256=digest,
            )
        except JobCancelled as exc:
            self._set_terminal_state(
                operation_id, "cancelled", error=str(exc),
                progress={"phase": "cancelled", "completed": False},
            )
        except Exception as exc:
            self._set_terminal_state(
                operation_id, "failed", error=str(exc),
                progress={"phase": "failed", "completed": False, "failure_detail": str(exc)},
            )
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
            # Apply age retention after acknowledging the verified checkpoint.
            # The default mark_stale mode is non-destructive; physical deletion
            # occurs only when the operator explicitly selected delete mode.
            self._prune_expired_artifacts(conn)
        return {"operation_id": operation_id, "status": "acknowledged", "already_acknowledged": False}

    def list_session(self, session_id: str, include_results: bool = False) -> list[dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute("SELECT * FROM maintenance_jobs WHERE session_id=? ORDER BY created_at DESC", (session_id,)).fetchall()
        return [self._decode(row, include_result=include_results) for row in rows]

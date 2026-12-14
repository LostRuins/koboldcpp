"""Short-lived recovery cache for streaming generations after TCP disconnects.

This cache does not restart generation. It retains the exact completed API
response under the request's existing genkey so a client can reconnect and
retrieve the result after the model finishes.
"""

from __future__ import annotations

import copy
import json
import threading
import time
from collections import OrderedDict
from typing import Any


class GenerationRecoveryStore:
    def __init__(self, ttl_seconds: int = 3600, max_entries: int = 32,
                 max_response_bytes: int = 8 * 1024 * 1024) -> None:
        self.ttl_seconds = max(60, int(ttl_seconds))
        self.max_entries = max(1, int(max_entries))
        self.max_response_bytes = max(64 * 1024, int(max_response_bytes))
        self._lock = threading.RLock()
        self._records: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _prune_locked(self, now: float) -> None:
        expired = [
            key for key, record in self._records.items()
            if record.get("state") not in {"queued", "running"}
            and now - float(record.get("updated_at", now)) > self.ttl_seconds
        ]
        for key in expired:
            self._records.pop(key, None)

        while len(self._records) > self.max_entries:
            removable = next(
                (key for key, record in self._records.items()
                 if record.get("state") not in {"queued", "running"}),
                None,
            )
            if removable is None:
                break
            self._records.pop(removable, None)

    def queue(self, genkey: str, api_format: int) -> bool:
        """Register an eligible streaming request before it waits for modelbusy."""
        key = str(genkey or "").strip()
        if not key or len(key) > 256:
            return False
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            existing = self._records.get(key)
            if existing is not None:
                # A genkey identifies exactly one request. Do not silently
                # rebind it to a second request, even if the old entry expired
                # only partially or is still queued/running.
                return False
            self._records[key] = {
                "genkey": key,
                "api_format": int(api_format),
                "state": "queued",
                "started_at": now,
                "updated_at": now,
            }
            self._prune_locked(now)
            return self._records.get(key) is not None

    def begin(self, genkey: str, api_format: int) -> None:
        key = str(genkey or "").strip()
        if not key or len(key) > 256:
            return
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            existing = self._records.get(key)
            if existing is not None and existing.get("state") == "queued" and int(existing.get("api_format", -1)) == int(api_format):
                existing["state"] = "running"
                existing["updated_at"] = now
                self._records.move_to_end(key)
            else:
                self._records[key] = {
                    "genkey": key,
                    "api_format": int(api_format),
                    "state": "running",
                    "started_at": now,
                    "updated_at": now,
                }
            self._prune_locked(now)

    def remove(self, genkey: str) -> bool:
        """Remove a pre-registration when the request is rejected before starting."""
        key = str(genkey or "").strip()
        if not key:
            return False
        with self._lock:
            record = self._records.get(key)
            # Only a queued pre-registration may be removed. Once generation
            # starts, preserve the running recovery record even if a caller
            # mistakenly reaches this cleanup path.
            if record is None or record.get("state") != "queued":
                return False
            self._records.pop(key, None)
            return True

    def fail_if_queued(self, genkey: str, message: str) -> bool:
        key = str(genkey or "").strip()
        if not key:
            return False
        now = time.time()
        with self._lock:
            record = self._records.get(key)
            if record is None or record.get("state") != "queued":
                return False
            record["state"] = "failed"
            record["error"] = str(message or "Request exited before generation started")[:2000]
            record["updated_at"] = now
            self._records.move_to_end(key)
            self._prune_locked(now)
            return True

    def complete(self, genkey: str, response: Any) -> bool:
        key = str(genkey or "").strip()
        if not key:
            return False
        try:
            encoded = json.dumps(response, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
        except Exception:
            self.fail(key, "The completed response could not be serialized for recovery.")
            return False
        if len(encoded) > self.max_response_bytes:
            self.fail(key, f"Completed response exceeds the recovery limit ({self.max_response_bytes} bytes).")
            return False

        now = time.time()
        with self._lock:
            record = self._records.get(key)
            if record is None:
                return False
            record["state"] = "completed"
            record["response"] = copy.deepcopy(response)
            record["response_bytes"] = len(encoded)
            record["updated_at"] = now
            self._records.move_to_end(key)
            self._prune_locked(now)
            return True

    def fail(self, genkey: str, message: str) -> None:
        key = str(genkey or "").strip()
        if not key:
            return
        now = time.time()
        with self._lock:
            record = self._records.get(key)
            if record is None:
                return
            record["state"] = "failed"
            record["error"] = str(message or "Generation failed")[:2000]
            record["updated_at"] = now
            self._records.move_to_end(key)
            self._prune_locked(now)

    def snapshot(self, genkey: str) -> dict[str, Any] | None:
        key = str(genkey or "").strip()
        if not key:
            return None
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            record = self._records.get(key)
            if record is None:
                return None
            self._records.move_to_end(key)
            return copy.deepcopy(record)

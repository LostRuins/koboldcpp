"""Optional ContextVault export/index bridge for KoboldCpp ACM.

The bridge is deliberately provider-client agnostic. KoboldCpp supplies a
callable which invokes an already-connected MCP tool by name. ContextVault
failures are reported as a separate status and do not invalidate Lite's
verified local archive/checkpoint unless strict mode is explicitly enabled.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Callable, Iterable

from contextvault_batch import normalize_contextvault_batch_arguments


class ContextVaultIntegrationError(RuntimeError):
    pass


class ContextVaultToolError(ContextVaultIntegrationError):
    """A provider returned an application/protocol error; retrying unchanged input is unsafe."""


def _jsonable(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, default=str)


def _decode_mcp_result(response: Any) -> Any:
    """Decode JSON-RPC MCP tools/call result into its structured payload."""
    if not isinstance(response, dict):
        raise ContextVaultIntegrationError(f"MCP returned {type(response).__name__}, expected an object")
    if response.get("error"):
        error = response["error"]
        raise ContextVaultToolError(f"MCP JSON-RPC error: {error.get('message', error)}")
    result = response.get("result", response)
    if not isinstance(result, dict):
        return result
    if result.get("isError"):
        pieces = [item.get("text", "") for item in result.get("content", []) if isinstance(item, dict)]
        raise ContextVaultToolError("ContextVault tool reported an error: " + "\n".join(pieces))
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                text = item["text"]
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return text
    return result


class ContextVaultIntegration:
    REQUIRED_TOOLS = {
        "context_create_project",
        "context_ingest_text",
        "context_read",
        "context_persist_research_batch",
        "context_outline",
        "context_related",
    }

    def __init__(
        self,
        tools_provider: Callable[[], Iterable[dict[str, Any]]],
        tool_call: Callable[[str, dict[str, Any]], Any],
        *,
        project_id: str | None = None,
        retries: int = 2,
        retry_base_seconds: float = 1.0,
        max_archive_bytes: int | None = None,
        require_archive: bool | None = None,
        require_index: bool | None = None,
    ) -> None:
        self.tools_provider = tools_provider
        self.tool_call = tool_call
        self.project_id = (project_id or os.environ.get("CONTEXT_VAULT_PROJECT_ID") or "KoboldCpp_Context").strip()
        self.retries = max(0, min(int(retries), 4))
        self.retry_base_seconds = max(0.1, float(retry_base_seconds))
        self.max_archive_bytes = max_archive_bytes or int(os.environ.get("CONTEXT_VAULT_MAX_ARCHIVE_BYTES", str(32 * 1024 * 1024)))
        self.require_archive = self._env_bool("CONTEXT_VAULT_REQUIRE_ARCHIVE", False) if require_archive is None else bool(require_archive)
        self.require_index = self._env_bool("CONTEXT_VAULT_REQUIRE_INDEX", False) if require_index is None else bool(require_index)

    @staticmethod
    def _env_bool(name: str, default: bool) -> bool:
        value = os.environ.get(name)
        if value is None:
            return default
        return value.strip().lower() in {"1", "true", "yes", "on"}

    def available(self) -> tuple[bool, list[str]]:
        try:
            tools = list(self.tools_provider() or [])
        except Exception as exc:
            return False, [f"tool discovery failed: {exc}"]
        names = {tool.get("name") for tool in tools if isinstance(tool, dict)}
        missing = sorted(self.REQUIRED_TOOLS - names)
        return not missing, missing

    def _call_once(self, name: str, arguments: dict[str, Any]) -> Any:
        raw = self.tool_call(name, arguments)
        return _decode_mcp_result(raw)

    def _call_retry(self, name: str, arguments: dict[str, Any]) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return self._call_once(name, arguments)
            except ContextVaultToolError:
                # Provider-side validation/database errors are deterministic for
                # unchanged arguments. Do not repeat them; surface the exact error.
                raise
            except Exception as exc:
                last_error = exc
                if attempt >= self.retries:
                    break
                time.sleep(self.retry_base_seconds * (2 ** attempt))
        raise ContextVaultIntegrationError(f"{name} failed after {self.retries + 1} attempt(s): {last_error}") from last_error

    def _project_for(self, snapshot: dict[str, Any], explicit_project_id: str | None = None) -> str:
        metadata = snapshot.get("metadata") if isinstance(snapshot.get("metadata"), dict) else {}
        value = explicit_project_id or metadata.get("context_vault_project_id") or self.project_id
        value = str(value or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", value):
            raise ContextVaultIntegrationError("ContextVault project_id must contain only letters, digits, dot, underscore, or hyphen (max 80 characters).")
        return value

    def archive_snapshot(
        self,
        snapshot: Any,
        session_id: str,
        ticket: str,
        *,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        available, missing = self.available()
        if not available:
            return {"status": "unavailable", "missing_tools": missing}
        if not isinstance(snapshot, dict):
            return {"status": "failed", "error": "maintenance snapshot must be a JSON object"}
        try:
            project = self._project_for(snapshot, project_id)
            archive_text = _jsonable(snapshot)
            encoded = archive_text.encode("utf-8")
            if len(encoded) > self.max_archive_bytes:
                raise ContextVaultIntegrationError(
                    f"Session archive is {len(encoded)} bytes; configured ContextVault archive limit is {self.max_archive_bytes} bytes."
                )
            archive_sha = hashlib.sha256(encoded).hexdigest()
            title_meta = snapshot.get("metadata") if isinstance(snapshot.get("metadata"), dict) else {}
            human_title = str(title_meta.get("conversation_title") or title_meta.get("title") or "KoboldCpp session archive").strip()
            title = f"{human_title[:360]} — {session_id[:12]}"
            source_key = "acm-" + hashlib.sha256(f"{session_id}:{ticket}".encode("utf-8")).hexdigest()[:24]

            project_result = self._call_retry(
                "context_create_project",
                {
                    "project_id": project,
                    "title": project,
                    "objective": "Local, searchable archives and compaction-derived indexes from KoboldCpp automatic context maintenance.",
                },
            )
            if not isinstance(project_result, dict) or project_result.get("status") != "ok":
                raise ContextVaultIntegrationError(f"ContextVault project creation returned an unexpected result: {project_result!r}")

            ingest = self._call_retry(
                "context_ingest_text",
                {
                    "project_id": project,
                    "title": title,
                    "content": archive_text,
                    "source_key": source_key,
                    "extension": "json",
                },
            )
            if not isinstance(ingest, dict) or ingest.get("status") not in {"indexed", "already_indexed"}:
                raise ContextVaultIntegrationError(f"Session archive was not indexed: {ingest!r}")
            document_id = ingest.get("document_id")
            first_chunks = ingest.get("first_chunk_ids") or []
            if not isinstance(document_id, str) or not document_id or not first_chunks or not isinstance(first_chunks[0], str):
                raise ContextVaultIntegrationError("ContextVault ingestion did not return document_id and first_chunk_ids.")

            readback = self._call_retry("context_read", {"chunk_ids": [first_chunks[0]], "max_chars": 2048})
            passages = readback.get("passages") if isinstance(readback, dict) else None
            if not isinstance(passages, list) or not passages:
                raise ContextVaultIntegrationError("ContextVault archive chunk read-back returned no passages.")
            passage = passages[0]
            if passage.get("error") or passage.get("document_id") != document_id or not isinstance(passage.get("text"), str) or not passage["text"]:
                raise ContextVaultIntegrationError(f"ContextVault archive chunk read-back failed verification: {passage!r}")

            return {
                "status": "verified",
                "project_id": project,
                "document_id": document_id,
                "chunk_count": int(ingest.get("chunk_count", 0) or 0),
                "archive_sha256": archive_sha,
                "source_key": source_key,
                "title": title,
                "first_chunk_id": first_chunks[0],
                "idempotent_ingest": ingest.get("status") == "already_indexed",
            }
        except Exception as exc:
            return {"status": "failed", "error": str(exc)}

    @staticmethod
    def _state_items(state: dict[str, Any], key: str) -> list[str]:
        value = state.get(key, [])
        if not isinstance(value, list):
            return []
        output: list[str] = []
        for item in value:
            if isinstance(item, str):
                item = item.strip()
            else:
                item = _jsonable(item)
            if item:
                output.append(item)
        return output

    @staticmethod
    def _chunks_for_summary(text: str, limit: int = 18000) -> list[str]:
        text = text.strip()
        if not text:
            return []
        parts: list[str] = []
        while len(text) > limit:
            split_at = text.rfind("\n", 0, limit)
            if split_at < limit // 2:
                split_at = limit
            parts.append(text[:split_at].strip())
            text = text[split_at:].strip()
        if text:
            parts.append(text)
        return parts

    def persist_compaction(self, state: Any, archive: dict[str, Any], session_id: str, ticket: str) -> dict[str, Any]:
        if not isinstance(archive, dict) or archive.get("status") != "verified":
            return {"status": "skipped", "reason": "ContextVault source archive was not verified"}
        available, missing = self.available()
        if not available:
            return {"status": "unavailable", "missing_tools": missing}
        if not isinstance(state, dict):
            return {"status": "failed", "error": "compacted state must be a JSON object"}
        try:
            project = str(archive["project_id"])
            document_id = str(archive["document_id"])
            archive_sha = str(archive["archive_sha256"])
            state_text = _jsonable(state)
            state_sha = hashlib.sha256(state_text.encode("utf-8")).hexdigest()
            batch_id = "ACM-" + hashlib.sha256(
                f"{session_id}:{ticket}:{archive_sha}:{state_sha}".encode("utf-8")
            ).hexdigest()[:40].upper()

            raw_summary = state.get("summary")
            if not isinstance(raw_summary, str) or not raw_summary.strip():
                raw_summary = "No narrative summary was emitted. See the topic summaries and original session archive."
            root_node_id = "SUM-" + hashlib.sha256(f"{batch_id}:root".encode()).hexdigest()[:12].upper()
            summaries: list[dict[str, Any]] = [{
                "node_type": "document",
                "title": f"Compacted session — {session_id[:12]}",
                "summary": raw_summary.strip()[:20000],
                "source_refs": [document_id],
                "parent_id": "",
                "node_id": root_node_id,
            }]

            section_titles = {
                "facts": "Verified facts from compaction",
                "decisions": "Decisions and rationale",
                "constraints": "Constraints and requirements",
                "open_questions": "Open questions",
                "pending_tasks": "Pending tasks",
                "completed_tasks": "Completed tasks",
                "identifiers": "Important identifiers",
                "evidence_refs": "Evidence references",
                "tool_results": "Tool results and execution records",
                "warnings": "Warnings and caveats",
            }
            for key, heading in section_titles.items():
                values = self._state_items(state, key)
                if not values:
                    continue
                body = "\n".join(f"- {value}" for value in values)
                for part_index, part in enumerate(self._chunks_for_summary(f"{heading}\n{body}"), 1):
                    summaries.append({
                        "node_type": "topic",
                        "title": f"{heading} ({part_index})"[:500],
                        "summary": part[:20000],
                        "source_refs": [document_id],
                        "parent_id": root_node_id,
                        "node_id": "SUM-" + hashlib.sha256(f"{batch_id}:{key}:{part_index}".encode()).hexdigest()[:12].upper(),
                    })

            facts = self._state_items(state, "facts")
            max_findings = 40
            findings: list[dict[str, Any]] = []
            for index, fact in enumerate(facts[:max_findings], 1):
                title = fact.split("\n", 1)[0].strip()[:480] or f"Compacted fact {index:02d}"
                findings.append({
                    "title": title,
                    "conclusion": fact[:20000],
                    "evidence_refs": [document_id],
                    # Compaction output is not a substitute for independent source assessment.
                    "confidence": "unassessed",
                    "unresolved_questions": [],
                    "finding_id": "FND-" + hashlib.sha256(f"{batch_id}:fact:{index}".encode()).hexdigest()[:12].upper(),
                })
            if len(facts) > max_findings:
                overflow = "Additional facts not expanded into individual finding records:\n" + "\n".join(f"- {x}" for x in facts[max_findings:])
                for part_index, part in enumerate(self._chunks_for_summary(overflow), 1):
                    summaries.append({
                        "node_type": "topic",
                        "title": f"Additional compacted facts ({part_index})",
                        "summary": part[:20000],
                        "source_refs": [document_id],
                        "parent_id": root_node_id,
                        "node_id": "SUM-" + hashlib.sha256(f"{batch_id}:facts-overflow:{part_index}".encode()).hexdigest()[:12].upper(),
                    })

            if len(summaries) + len(findings) > 100:
                raise ContextVaultIntegrationError("Generated ContextVault index exceeds the 100-record atomic-batch limit.")
            payload, normalization_notes = normalize_contextvault_batch_arguments({
                "project_id": project,
                "summaries": summaries,
                "findings": findings,
                "batch_id": batch_id,
            })
            saved = self._call_retry("context_persist_research_batch", payload)
            if not isinstance(saved, dict) or saved.get("status") != "saved" or saved.get("batch_id") != batch_id:
                raise ContextVaultIntegrationError(f"ContextVault returned an unexpected batch result: {saved!r}")

            outline = self._call_retry("context_outline", {"project_id": project})
            outline_documents = outline.get("documents", []) if isinstance(outline, dict) else []
            if not any(isinstance(item, dict) and item.get("document_id") == document_id for item in outline_documents):
                raise ContextVaultIntegrationError("ContextVault outline read-back no longer contains the indexed source document.")

            # context_outline intentionally limits findings to the 50 most
            # recent records. context_related has no such limit and verifies
            # exactly the records linked to this session archive.
            related = self._call_retry("context_related", {"project_id": project, "item_id": document_id})
            related_summaries = related.get("referencing_summaries", []) if isinstance(related, dict) else []
            related_findings = related.get("referencing_findings", []) if isinstance(related, dict) else []
            summary_ids = {item.get("node_id") for item in related_summaries if isinstance(item, dict)}
            finding_ids = {item.get("finding_id") for item in related_findings if isinstance(item, dict)}
            expected_summaries = {item["node_id"] for item in summaries}
            expected_findings = {item["finding_id"] for item in findings}
            if not expected_summaries.issubset(summary_ids) or not expected_findings.issubset(finding_ids):
                raise ContextVaultIntegrationError(
                    "ContextVault batch saved but relationship read-back did not contain all expected summary/finding IDs."
                )
            return {
                "status": "verified",
                "project_id": project,
                "batch_id": batch_id,
                "summary_count": len(summaries),
                "finding_count": len(findings),
                "summary_ids": sorted(expected_summaries),
                "finding_ids": sorted(expected_findings),
                "idempotent_replay": bool(saved.get("idempotent_replay")),
                "normalization_notes": normalization_notes,
            }
        except Exception as exc:
            return {"status": "failed", "error": str(exc)}

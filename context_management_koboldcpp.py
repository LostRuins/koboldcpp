"""KoboldCpp adapter with backend-owned asynchronous compaction jobs.

This replaces the prior synchronous adapter. It preserves the existing runtime
protocol for configure/begin/archive/checkpoint/complete/rollover and moves only
POST /compact into a durable background operation. Interactive generation is
not moved to a background job.

The KoboldCpp integration must pass its existing model-busy lock at construction:
    context_management = KoboldCppContextManagement(model_lock=modelbusy)
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import threading
import time
from typing import Any, Callable, Mapping, Optional
from urllib.parse import unquote

from context_management_runtime import ContextManagementRuntime
from context_management_api import ContextManagementHTTPError
from context_management_jobs import ContextManagementJobs, JobCancelled, JobError
from context_focus_store import ContextFocusStore, ContextFocusStoreError


class KoboldCppContextManagement:
    BASE = "/api/extra/context-management"

    def __init__(
        self,
        runtime: Optional[ContextManagementRuntime] = None,
        *,
        model_lock: Any = None,
        job_manager: Optional[ContextManagementJobs] = None,
        external_archive: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
        external_persist: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
        external_policy: Optional[Callable[[], dict[str, Any]]] = None,
        focus_store: Optional[ContextFocusStore] = None,
    ):
        self.runtime = runtime or ContextManagementRuntime()
        self.model_lock = model_lock
        self.jobs = job_manager or ContextManagementJobs()
        # Optional integration hooks are provider-neutral. The core does not
        # import or identify a particular knowledge store or MCP tool.
        self.external_archive = external_archive
        self.external_persist = external_persist
        self.external_policy = external_policy
        # Context Focus owns its task snapshots locally. It has no dependency on
        # ContextVault, MCP, or the external archive/index providers.
        # Initialize Context Focus storage lazily. A missing/read-only data
        # directory must never prevent KoboldCpp from starting when the feature
        # is disabled; the first focus endpoint reports a clear 503 instead.
        self._focus_store = focus_store
        self._focus_store_init_error: Optional[Exception] = None

    def _get_focus_store(self) -> ContextFocusStore:
        if self._focus_store is not None:
            return self._focus_store
        if self._focus_store_init_error is not None:
            raise ContextManagementHTTPError(503, f"Kobold-owned Context Focus storage is unavailable: {self._focus_store_init_error}", "context_focus_storage_unavailable")
        try:
            self._focus_store = ContextFocusStore()
            return self._focus_store
        except Exception as error:
            self._focus_store_init_error = error
            raise ContextManagementHTTPError(503, f"Kobold-owned Context Focus storage could not be initialized: {error}", "context_focus_storage_unavailable") from error

    @staticmethod
    def session_id(headers: Mapping[str, Any]) -> Optional[str]:
        value = headers.get(ContextManagementRuntime.SESSION_HEADER)
        return str(value).strip() if value else None

    @staticmethod
    def _body_object(body: Any) -> dict[str, Any]:
        import json
        if isinstance(body, bytes):
            body = body.decode("utf-8")
        if isinstance(body, str):
            body = json.loads(body or "{}")
        if body is None:
            return {}
        if not isinstance(body, dict):
            raise ContextManagementHTTPError(400, "Request body must be a JSON object", "invalid_body")
        return body

    @staticmethod
    def _raise_job_error(error: JobError) -> None:
        raise ContextManagementHTTPError(error.status_code, str(error), error.code) from error

    def get(
        self,
        path: str,
        headers: Mapping[str, Any],
        *,
        parallelrequests: int = 1,
    ) -> dict[str, Any]:
        sid = self.session_id(headers)
        focus_prefix = f"{self.BASE}/focus"
        if path.startswith(focus_prefix):
            if not sid:
                raise ContextManagementHTTPError(400, "X-KoboldCpp-Session-ID is required", "missing_session_id")
            focus_sid = str(headers.get("X-KoboldCpp-Focus-ID") or sid).strip()
            try:
                if path == f"{focus_prefix}/status":
                    return self._get_focus_store().status(focus_sid)
                if path == f"{focus_prefix}/tasks":
                    return {"session_id": sid, "tasks": self._get_focus_store().list_tasks(focus_sid)}
                task_prefix = f"{focus_prefix}/tasks/"
                if path.startswith(task_prefix):
                    task_id = unquote(path[len(task_prefix):].strip("/"))
                    if not task_id or "/" in task_id:
                        raise ContextManagementHTTPError(404, "Unknown Context Focus task", "not_found")
                    return self._get_focus_store().get_task(focus_sid, task_id)
            except ContextFocusStoreError as error:
                raise ContextManagementHTTPError(error.status_code, str(error), error.code) from error
            raise ContextManagementHTTPError(404, "Unknown Context Focus endpoint", "not_found")
        if path == f"{self.BASE}/artifacts/settings":
            return self.jobs.get_artifact_policy()
        if path == f"{self.BASE}/artifacts":
            return self.jobs.list_artifacts()
        artifact_read_prefix = self.BASE + "/artifacts/read/"
        if path.startswith(artifact_read_prefix):
            parts = [unquote(part) for part in path[len(artifact_read_prefix):].strip("/").split("/")]
            if len(parts) != 3 or not parts[0] or not parts[1] or len(parts[2]) != 64:
                raise ContextManagementHTTPError(404, "Unknown artifact read route", "not_found")
            try:
                return self.jobs.read_artifact_record(parts[0], parts[1], parts[2])
            except JobError as error:
                self._raise_job_error(error)
        operations_prefix = self.BASE + "/operations/"
        if path.startswith(operations_prefix):
            operation_id = unquote(path[len(operations_prefix):].strip("/"))
            if not operation_id or "/" in operation_id:
                raise ContextManagementHTTPError(404, "Unknown maintenance operation route", "not_found")
            try:
                return self.jobs.get(operation_id, sid or "")
            except JobError as error:
                self._raise_job_error(error)
        result = self.runtime.get(path, sid)
        if path == f"{self.BASE}/capabilities":
            result["supports_parallel_compaction"] = False
            result["supports_async_compaction_jobs"] = True
            result["supports_context_focus"] = True
            result["context_focus_storage"] = "kobold_owned_sqlite"
            if int(parallelrequests) > 1:
                result["supported"] = False
                result["disabled_reason"] = (
                    "Automatic context compaction is not enabled with continuous batching "
                    "in this initial implementation. Set parallel requests to 1."
                )
        return result

    def _acquire_model_lock(self, cancel_event: threading.Event, report: Callable[[dict[str, Any]], None]) -> None:
        if self.model_lock is None:
            raise JobError(
                "Backend-owned compaction requires the KoboldCpp model-busy lock. "
                "Initialize KoboldCppContextManagement(model_lock=modelbusy).",
                "model_lock_unavailable",
                501,
            )
        report({"phase": "waiting_for_model_lock", "completed_model_calls": 0})
        while not cancel_event.is_set():
            try:
                acquired = self.model_lock.acquire(timeout=0.25)
            except TypeError:
                # Some lock implementations do not accept a timeout. Do not use
                # an indefinite wait because queued jobs must remain cancellable.
                acquired = self.model_lock.acquire(False)
                if not acquired:
                    cancel_event.wait(0.25)
            if acquired:
                return
        raise JobCancelled("Compaction cancelled while waiting for the model lock")

    def _create_job_runner(
        self,
        session_id: str,
        body: dict[str, Any],
        token_count: Callable[[str], int],
        generate: Callable[..., Any],
    ) -> Callable[[threading.Event, Callable[[dict[str, Any]], None]], dict[str, Any]]:
        try:
            parameters = inspect.signature(generate).parameters.values()
            generate_accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)
            generate_accepts_attempt = generate_accepts_kwargs or any(p.name == "attempt" for p in parameters)
        except (TypeError, ValueError):
            generate_accepts_attempt = False

        def runner(
            cancel_event: threading.Event,
            report: Callable[[dict[str, Any]], None],
            *,
            artifact_store: Any = None,
        ) -> dict[str, Any]:
            # Lite has already verified its local archive. An optional external
            # archive capability may index the snapshot, but native archive and
            # checkpoint integrity never depend on an external provider.
            policy = self.external_policy() if self.external_policy else {}
            policy = policy if isinstance(policy, dict) else {}
            archive_result: dict[str, Any] = {"status": "not_configured"}
            require_archive = bool(policy.get("requireArchive", False))
            require_index = bool(policy.get("requireIndex", False))
            archive_configured = bool(policy.get("archiveCapabilityConfigured", self.external_archive is not None))
            persist_configured = bool(policy.get("persistCapabilityConfigured", self.external_persist is not None))
            if require_archive and not archive_configured:
                raise JobError(
                    "Conversation archive capability is required but no provider route is configured.",
                    "external_archive_unavailable",
                    503,
                )
            if require_index and not persist_configured:
                raise JobError(
                    "Compaction persistence capability is required but no provider route is configured.",
                    "external_index_unavailable",
                    503,
                )
            if self.external_archive is not None and archive_configured:
                if cancel_event.is_set():
                    raise JobCancelled("Compaction cancelled before external archive integration")
                report({"phase": "external_archive", "completed_model_calls": 0})
                archive_result = self.external_archive({
                    "snapshot": body.get("snapshot"),
                    "session_id": session_id,
                    "ticket": str(body.get("ticket", "")),
                    "project_id": body.get("external_project_id", policy.get("projectId")),
                })
                if not isinstance(archive_result, dict):
                    archive_result = {"status": "failed", "error": "External archive provider returned a non-object result."}
                if archive_result.get("status") != "verified" and require_archive:
                    raise JobError(
                        "External conversation archive was not verified: " + str(archive_result),
                        "external_archive_failed",
                        503,
                    )
                phase = "external_archive_verified" if archive_result.get("status") == "verified" else "external_archive_deferred"
                report({"phase": phase, "completed_model_calls": 0})

            self._acquire_model_lock(cancel_event, report)
            completed_model_calls = 0
            try:
                def cancellable_generate(prompt: str, max_output_tokens: int, **kwargs: Any) -> Any:
                    nonlocal completed_model_calls
                    if cancel_event.is_set():
                        raise JobCancelled("Compaction cancelled at a generation boundary")
                    completed_model_calls += 1
                    phase_match = re.search(r"(?:PHASE|phase)\s*:\s*([^\r\n]+)", prompt)
                    phase = phase_match.group(1).strip()[:80] if phase_match else "model_generation"
                    report({"phase": phase, "completed_model_calls": completed_model_calls - 1, "active_model_call": completed_model_calls})
                    if generate_accepts_attempt and "attempt" in kwargs:
                        result = generate(prompt, max_output_tokens, attempt=kwargs["attempt"])
                    else:
                        result = generate(prompt, max_output_tokens)
                    # Native generation is not interrupted mid-call. Cancellation
                    # is honored immediately after the current safe generation step.
                    if cancel_event.is_set():
                        raise JobCancelled("Compaction cancelled after the active model generation completed")
                    report({"phase": phase, "completed_model_calls": completed_model_calls, "active_model_call": None})
                    return result

                report({"phase": "compaction_running", "completed_model_calls": 0})
                result = self.runtime.post(
                    f"{self.BASE}/compact",
                    session_id,
                    body,
                    token_count=token_count,
                    generate=cancellable_generate,
                    artifact_store=artifact_store,
                    progress=report,
                )
                if cancel_event.is_set():
                    raise JobCancelled("Compaction cancelled before its result was committed")
                if not isinstance(result, dict) or result.get("status") != "compacted" or not isinstance(result.get("compacted_state"), dict):
                    raise JobError("Compaction runtime did not return a valid compacted state", "invalid_compaction_result", 500)
            finally:
                self.model_lock.release()

            # Optional persistence runs only after releasing the model lock.
            # The native compacted result and verified local checkpoint remain
            # authoritative if an external provider is missing or unavailable.
            if self.external_persist is not None and persist_configured:
                if cancel_event.is_set():
                    raise JobCancelled("Compaction cancelled before external persistence")
                report({"phase": "external_persist", "completed_model_calls": completed_model_calls})
                index_result = self.external_persist({
                    "compacted_state": result.get("compacted_state"),
                    "archive_result": archive_result,
                    "session_id": session_id,
                    "ticket": str(body.get("ticket", "")),
                })
                if not isinstance(index_result, dict):
                    index_result = {"status": "failed", "error": "External persistence provider returned a non-object result."}
                result["external_persistence"] = {"archive": archive_result, "index": index_result}
                if index_result.get("status") != "verified" and require_index:
                    raise JobError(
                        "External compaction index was not verified: " + str(index_result),
                        "external_index_failed",
                        503,
                    )
            report({"phase": "result_ready", "completed_model_calls": completed_model_calls})
            return result

        return runner

    def post(
        self,
        path: str,
        headers: Mapping[str, Any],
        body: Any,
        *,
        parallelrequests: int = 1,
        token_count: Optional[Callable[[str], int]] = None,
        generate: Optional[Callable[..., Any]] = None,
    ) -> dict[str, Any]:
        sid = self.session_id(headers)
        focus_prefix = f"{self.BASE}/focus"
        if path.startswith(focus_prefix):
            if not sid:
                raise ContextManagementHTTPError(400, "X-KoboldCpp-Session-ID is required", "missing_session_id")
            focus_sid = str(headers.get("X-KoboldCpp-Focus-ID") or sid).strip()
            data = self._body_object(body)
            try:
                if path == f"{focus_prefix}/configure":
                    return self._get_focus_store().configure(focus_sid, data)
                if path == f"{focus_prefix}/offload":
                    task_id = str(data.get("task_id") or "").strip()
                    payload = data.get("snapshot")
                    return self._get_focus_store().save_task(focus_sid, task_id, payload, state=str(data.get("state") or "offloaded"))
                if path == f"{focus_prefix}/save-active":
                    task_id = str(data.get("task_id") or "").strip()
                    payload = data.get("snapshot")
                    result = self._get_focus_store().save_task(focus_sid, task_id, payload, state="active")
                    return {"status": "saved", **result}
                if path == f"{focus_prefix}/switch":
                    target_id = str(data.get("target_task_id") or "").strip()
                    current = data.get("current_task_snapshot")
                    return self._get_focus_store().switch_task(focus_sid, target_id, current)
                if path == f"{focus_prefix}/activate":
                    task_id = str(data.get("task_id") or "").strip()
                    result = self._get_focus_store().get_task(focus_sid, task_id)
                    # Activation is a separate durable state transition. The
                    # currently active task must be saved before this endpoint.
                    self._get_focus_store().update_manifest(focus_sid, self._get_focus_store().list_tasks(focus_sid), task_id)
                    return {"status": "loaded", **result}
                if path == f"{focus_prefix}/manifest":
                    manifest = data.get("tasks", [])
                    return self._get_focus_store().update_manifest(focus_sid, manifest, str(data.get("active_task_id") or ""))
            except ContextFocusStoreError as error:
                raise ContextManagementHTTPError(error.status_code, str(error), error.code) from error
            raise ContextManagementHTTPError(404, "Unknown Context Focus endpoint", "not_found")
        if path == f"{self.BASE}/artifacts/settings":
            data = self._body_object(body)
            mode = str(data.get("lifecycle_mode", "mark_stale"))
            if mode == "delete" and data.get("confirm_destructive") is not True:
                raise ContextManagementHTTPError(
                    400,
                    "Enabling automatic artifact deletion requires confirm_destructive=true",
                    "artifact_delete_confirmation_required",
                )
            try:
                return self.jobs.set_artifact_policy(
                    retention_days=data.get("retention_days", 30),
                    lifecycle_mode=mode,
                )
            except JobError as error:
                self._raise_job_error(error)
        if path == f"{self.BASE}/artifacts/maintenance":
            return self.jobs.run_artifact_lifecycle()
        if path == f"{self.BASE}/artifacts/update":
            data = self._body_object(body)
            try:
                return self.jobs.save_artifact(
                    str(data.get("artifact_namespace", "")),
                    str(data.get("artifact_key", "")),
                    str(data.get("stage", "")),
                    str(data.get("input_sha256", "")),
                    data.get("artifact"),
                )
            except JobError as error:
                self._raise_job_error(error)
        if path == f"{self.BASE}/artifacts/search":
            data = self._body_object(body)
            stale_value = data.get("stale")
            stale_filter = stale_value if isinstance(stale_value, bool) else None
            return self.jobs.list_artifacts(
                stale=stale_filter,
                namespace=str(data.get("artifact_namespace", "") or ""),
                stage=str(data.get("stage", "") or ""),
                query=str(data.get("query", "") or ""),
                limit=data.get("limit", 100),
            )
        if path == f"{self.BASE}/artifacts/read":
            data = self._body_object(body)
            try:
                return self.jobs.read_artifact_record(
                    str(data.get("artifact_namespace", "")),
                    str(data.get("artifact_key", "")),
                    str(data.get("input_sha256", "")),
                )
            except JobError as error:
                self._raise_job_error(error)
        if path == f"{self.BASE}/artifacts/refresh":
            data = self._body_object(body)
            try:
                return self.jobs.refresh_artifact(
                    str(data.get("artifact_namespace", "")),
                    str(data.get("artifact_key", "")),
                    str(data.get("current_input_sha256", "")),
                )
            except JobError as error:
                self._raise_job_error(error)
        operations_prefix = self.BASE + "/operations/"
        if path.startswith(operations_prefix):
            suffix = path[len(operations_prefix):].strip("/").split("/")
            if len(suffix) != 2 or suffix[1] not in {"ack", "cancel"}:
                raise ContextManagementHTTPError(404, "Unknown maintenance operation route", "not_found")
            operation_id, action = unquote(suffix[0]), suffix[1]
            try:
                data = self._body_object(body)
                if action == "cancel":
                    return self.jobs.request_cancel(operation_id, sid or "")
                return self.jobs.acknowledge(
                    operation_id,
                    sid or "",
                    str(data.get("checkpoint_sha256", "")),
                    str(data.get("ticket", "")) or None,
                )
            except JobError as error:
                self._raise_job_error(error)

        if path == f"{self.BASE}/compact":
            if int(parallelrequests) > 1:
                raise ContextManagementHTTPError(
                    501,
                    "Automatic context compaction is unavailable with continuous batching in this initial implementation",
                    "parallel_compaction_unsupported",
                )
            if not sid:
                raise ContextManagementHTTPError(400, "X-KoboldCpp-Session-ID is required", "missing_session_id")
            if token_count is None or generate is None:
                raise ContextManagementHTTPError(501, "Model compaction callbacks are unavailable", "compaction_unavailable")
            try:
                data = self._body_object(body)
                ticket = str(data.get("ticket", ""))
                if not ticket:
                    raise ContextManagementHTTPError(400, "Maintenance ticket is required", "missing_ticket")
                runner = self._create_job_runner(sid, data, token_count, generate)
                snapshot = data.get("snapshot")
                try:
                    snapshot_json = json.dumps(
                        snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                    )
                except (TypeError, ValueError) as exc:
                    raise ContextManagementHTTPError(
                        400, "Compaction snapshot must be JSON-serializable", "invalid_snapshot"
                    ) from exc
                model_fingerprint = str(
                    getattr(generate, "model_fingerprint", "")
                    or f"{getattr(generate, '__module__', '')}:{getattr(generate, '__qualname__', type(generate).__name__)}"
                )
                context_fingerprint = str(getattr(generate, "compaction_context_limit", ""))
                namespace_material = json.dumps(
                    {
                        "session_id": sid,
                        "snapshot_sha256": hashlib.sha256(snapshot_json.encode("utf-8")).hexdigest(),
                        "model": model_fingerprint,
                        "context_limit": context_fingerprint,
                        "compaction_schema": 2,
                    },
                    ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                )
                artifact_namespace = "acm-v2:" + hashlib.sha256(namespace_material.encode("utf-8")).hexdigest()
                return self.jobs.submit(
                    sid, ticket, runner, artifact_namespace=artifact_namespace
                )
            except JobError as error:
                self._raise_job_error(error)

        return self.runtime.post(
            path,
            sid,
            body,
            token_count=token_count,
            generate=generate,
        )

    def preflight(
        self,
        headers: Mapping[str, Any],
        genparams: Mapping[str, Any],
        context_limit: int,
        token_count_text: Callable[[str, bool], int],
        *,
        parallelrequests: int = 1,
    ) -> dict[str, Any]:
        if int(parallelrequests) > 1 and str(headers.get("X-KoboldCpp-Context-Management", "")).strip().lower() in {"1", "true", "yes", "on"}:
            return {
                "allowed": False,
                "reason": "parallel_compaction_unsupported",
                "status": None,
                "prompt_tokens": -1,
                "max_completion_tokens": 0,
            }
        return self.runtime.preflight_generation(
            self.session_id(headers),
            headers,
            str(genparams.get("prompt", "") or ""),
            str(genparams.get("memory", "") or ""),
            int(context_limit),
            token_count_text,
        )

    def record_generation(
        self,
        headers: Mapping[str, Any],
        generation_result: Mapping[str, Any],
        context_limit: int,
    ) -> Optional[dict[str, Any]]:
        return self.runtime.record_generation(
            self.session_id(headers),
            int(generation_result.get("prompt_tokens", 0) or 0),
            int(generation_result.get("completion_tokens", 0) or 0),
            int(context_limit),
            headers,
        )

    @staticmethod
    def error_payload(exc: Exception) -> tuple[int, dict[str, Any]]:
        return ContextManagementRuntime.error_payload(exc)


# Stage-specific GBNF grammars. A union root is unsafe here: for example, a
# batch prompt could legally terminate as a single-item MAP object, which the
# batch parser then rejects after spending a full generation call.
_COMPACTION_GBNF_RULES = r"""
compact-batch-root ::= ws "{" ws "\"items\"" ws ":" ws "[" ws compact-batch-row (ws "," ws compact-batch-row)* ws "]" ws "}" ws
compact-batch-row ::= ws "{" ws "\"i\"" ws ":" ws integer ws "," ws "\"s\"" ws ":" ws nonempty-json-string (ws "," ws compact-array-field)* ws "}"
integer ::= "0" | [1-9] [0-9]*

compact-map-root ::= ws "{" ws "\"s\"" ws ":" ws nonempty-json-string (ws "," ws compact-array-field)* ws "}" ws
compact-array-field ::= compact-array-key ws ":" ws string-array
compact-array-key ::= "\"f\"" | "\"d\"" | "\"c\"" | "\"q\"" | "\"p\"" | "\"x\"" | "\"n\"" | "\"e\"" | "\"t\"" | "\"w\""

compact-continuity-root ::= ws "{" ws summary-key ws ":" ws nonempty-json-string ws "}" ws

full-continuity-root ::= ws "{" ws summary-key ws ":" ws nonempty-json-string ws "," ws facts-key ws ":" ws string-array ws "," ws decisions-key ws ":" ws string-array ws "," ws constraints-key ws ":" ws string-array ws "," ws open-questions-key ws ":" ws string-array ws "," ws pending-tasks-key ws ":" ws string-array ws "," ws completed-tasks-key ws ":" ws string-array ws "," ws pending-user-request-key ws ":" ws json-string ws "," ws resume-instruction-key ws ":" ws json-string ws "," ws active-tool-cycle-key ws ":" ws json-string ws "," ws identifiers-key ws ":" ws string-array ws "," ws evidence-refs-key ws ":" ws string-array ws "," ws tool-results-key ws ":" ws string-array ws "," ws warnings-key ws ":" ws string-array ws "}" ws

summary-key ::= "\"summary\""
facts-key ::= "\"facts\""
decisions-key ::= "\"decisions\""
constraints-key ::= "\"constraints\""
open-questions-key ::= "\"open_questions\""
pending-tasks-key ::= "\"pending_tasks\""
completed-tasks-key ::= "\"completed_tasks\""
pending-user-request-key ::= "\"pending_user_request\""
resume-instruction-key ::= "\"resume_instruction\""
active-tool-cycle-key ::= "\"active_tool_cycle\""
identifiers-key ::= "\"identifiers\""
evidence-refs-key ::= "\"evidence_refs\""
tool-results-key ::= "\"tool_results\""
warnings-key ::= "\"warnings\""

# Do not allow arbitrary runs of literal spaces inside generated strings.
# The previous rule admitted spaces as ordinary json-char values, allowing a
# constrained model to spend thousands of tokens on whitespace inside an
# unterminated JSON string. One single space is allowed only between visible
# content characters; control whitespace must use JSON escapes (\\n, etc.).
json-string ::= "\"" json-content? "\""
nonempty-json-string ::= "\"" json-content "\""
json-content ::= json-value-char (json-value-char | " " json-value-char)*
json-value-char ::= [^"\\\x00-\x20] | "\\" (["\\/bfnrt] | "u" hex hex hex hex)
string-array ::= "[" ws (json-string (ws "," ws json-string)*)? ws "]"
hex ::= [0-9a-fA-F]
ws ::= [ \t\n\r]?
"""

_COMPACTION_GBNF_ROOTS = {
    "batch": "compact-batch-root",
    "compact_map": "compact-map-root",
    "compact_continuity": "compact-continuity-root",
    "full_continuity": "full-continuity-root",
}


def _compaction_gbnf_for_schema(schema: str) -> str:
    root = _COMPACTION_GBNF_ROOTS.get(str(schema or ""), _COMPACTION_GBNF_ROOTS["full_continuity"])
    return f"root ::= {root}\n" + _COMPACTION_GBNF_RULES


# Backward-compatible constant for integrations importing the old symbol.
# Native generation below deliberately uses a stage-specific root instead.
_COMPACTION_STATE_GBNF = _compaction_gbnf_for_schema("full_continuity")


def _infer_compaction_schema(prompt: str) -> str:
    """Best-effort schema selection for legacy callers that omit `schema`."""
    lowered = str(prompt or "").lower()
    if '"items"' in lowered and ("input order" in lowered or "input segments" in lowered or "input items" in lowered):
        return "batch"
    if "return only this compact json object" in lowered or '"summary":"one concise' in lowered:
        return "compact_continuity"
    if "return one valid json object using compact keys" in lowered or "phase: map" in lowered or "phase: reduce" in lowered:
        return "compact_map"
    return "full_continuity"


def make_native_compaction_generator(
    native_generate: Callable[..., dict[str, Any]],
    context_limit: int,
) -> Callable[..., dict[str, Any]]:
    """Generate schema-constrained compaction JSON and retain native diagnostics.

    The model lock is acquired by the job worker, not by this callback. The
    callback therefore assumes its caller owns the shared model-busy lock.
    The GBNF root supports the exact compact MAP, MAP-batch, compact continuity,
    and full continuity schemas. EOS is not legal before a complete state object
    has been generated. The native stop/token metadata
    is returned to context_compaction for actionable failure diagnostics.
    """
    def _generate(prompt: str, max_output_tokens: int, *, attempt: int = 0, schema: str | None = None) -> dict[str, Any]:
        attempt = max(0, int(attempt))
        selected_schema = schema if schema in _COMPACTION_GBNF_ROOTS else _infer_compaction_schema(prompt)
        grammar = _compaction_gbnf_for_schema(selected_schema)
        # The prior first attempt used temperature=0.1/top_k=1, which is
        # extremely greedy and can select EOS immediately. Constrained JSON
        # decoding makes modest sampling safer without sacrificing structure.
        sampling = (
            (0.20, 40, 0.95),
            (0.30, 60, 0.97),
            (0.40, 80, 0.98),
            (0.45, 100, 0.98),
        )[min(attempt, 3)]
        temperature, top_k, top_p = sampling
        generation_request = {
            "prompt": prompt,
            "memory": "",
            "max_context_length": int(context_limit),
            "max_length": int(max_output_tokens),
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "rep_pen": 1.0,
            "stop_sequence": [],
            "ban_eos_token": False,
            "grammar": grammar,
        }
        # A native generation failure (stopreason=-2) can be transient on the
        # Vulkan path: e.g. vk::CommandBuffer::begin fails while the backend is
        # recovering. Do not fail the entire durable compaction job immediately.
        # Retry only this generation, with a short backoff; do not retry user
        # aborts (stopreason=-1), malformed results, or arbitrary exceptions.
        # KOBOLDCPP_CONTEXT_VULKAN_RETRY_MAX_ATTEMPTS controls the retry ceiling.
        # Unset keeps the conservative default; <= 0 means unlimited retries.
        retry_delays = (0.5, 1.0, 2.0)
        retry_limit_raw = os.environ.get("KOBOLDCPP_CONTEXT_VULKAN_RETRY_MAX_ATTEMPTS")
        try:
            retry_limit = 3 if retry_limit_raw is None or not retry_limit_raw.strip() else int(retry_limit_raw.strip())
        except (TypeError, ValueError):
            retry_limit = 3
        native_retry_count = 0
        native_retry_wait_seconds = 0.0
        while True:
            try:
                result = native_generate(generation_request, stream_flag=False)
            except Exception as exc:
                normalized_error = str(exc).lower().replace(" ", "")
                is_command_buffer_begin = "vk::commandbuffer::begin" in normalized_error
                if not is_command_buffer_begin or (retry_limit > 0 and native_retry_count >= retry_limit):
                    raise
                delay = retry_delays[min(native_retry_count, len(retry_delays) - 1)]
                native_retry_count += 1
                native_retry_wait_seconds += delay
                print(
                    "[Compaction] Transient Vulkan command-buffer initialization error; "
                    f"retrying native generation {native_retry_count}/"
                    f"{'unlimited' if retry_limit <= 0 else retry_limit} "
                    f"after {delay:.1f}s: {exc}",
                    flush=True,
                )
                time.sleep(delay)
                continue
            # Native stopreason=-2 is generic and does not identify Vulkan; do
            # not retry it blindly. Retry only when the Python/native exception
            # explicitly identifies vk::CommandBuffer::begin above.
            break
        if not isinstance(result, dict):
            raise RuntimeError("Native generator returned an invalid result")
        return {
            "status": result.get("status", -1),
            "text": result.get("text", ""),
            "completion_tokens": result.get("completion_tokens"),
            "stopreason": result.get("stopreason"),
            "prompt_tokens": result.get("prompt_tokens"),
            "attempt": attempt,
            "native_retry_count": native_retry_count,
            "native_retry_wait_seconds": round(native_retry_wait_seconds, 3),
            "max_output_tokens": int(max_output_tokens),
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "grammar_enforced": True,
            "grammar_schema": selected_schema,
        }
    _generate.model_fingerprint = ""
    _generate.compaction_context_limit = int(context_limit)
    return _generate

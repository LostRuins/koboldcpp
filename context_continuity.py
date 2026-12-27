"""Backend-independent request/response continuity ledger for Automatic Context Management.

The ledger preserves each explicit user request independently from the assistant's
results. The browser owns capture and persistence; this module validates and compacts
the structured ledger without making any particular storage, search, or knowledge-base
system mandatory.

External knowledge providers are intentionally optional. Implementations can use
the provider protocols below to index requests and research topics across sessions.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable


class ContinuityError(RuntimeError):
    """Continuity data could not be safely normalized or compacted."""


SummaryGenerator = Callable[[str, str, str, int], dict[str, Any]]
TokenCounter = Callable[[str], int]


@runtime_checkable
class ContinuityLedgerProvider(Protocol):
    """Provider contract for durable ledger storage (IndexedDB is Lite's default)."""

    def load_ledger(self, conversation_id: str) -> Mapping[str, Any] | None:
        """Load the latest ledger for a logical conversation."""
        ...

    def save_ledger(self, conversation_id: str, ledger: Mapping[str, Any]) -> str:
        """Persist a ledger revision and return a stable provider reference."""
        ...


@runtime_checkable
class ContinuityKnowledgeProvider(Protocol):
    """Optional cross-session search/index interface for future knowledge adapters.

    An optional knowledge-provider adapter can implement these operations.
    ACM's upstream core does not instantiate this protocol or depend on one.
    """

    def index_request(self, task_id: str, request: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
        ...

    def index_result(self, task_id: str, result: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
        ...

    def upsert_research_topic(self, topic_id: str, topic: Mapping[str, Any]) -> None:
        ...

    def search_requests(self, query: str, limit: int = 10) -> Sequence[Mapping[str, Any]]:
        ...

    def search_research_topics(self, query: str, limit: int = 10) -> Sequence[Mapping[str, Any]]:
        ...

    def get_task(self, task_id: str) -> Mapping[str, Any] | None:
        ...


@dataclass(frozen=True)
class ContinuityCompactionConfig:
    """Bounds for preserving the request/result ledger inside the maintenance reserve."""

    ledger_token_budget: int
    request_verbatim_max_tokens: int = 512
    request_summary_output_tokens: int = 320
    response_summary_output_tokens: int = 448
    response_chunk_target_tokens: int = 1800
    request_chunk_target_tokens: int = 1800
    response_verbatim_max_tokens: int = 128
    max_tasks: int = 512
    max_events_per_task: int = 4096
    # Avoid duplicating a verified Context Focus manifest already carried in
    # the top-level checkpoint metadata. Lite rehydrates it after rollover.
    externalize_context_focus_state: bool = False

    def validate(self) -> None:
        if self.ledger_token_budget < 256:
            raise ContinuityError("Continuity-ledger token budget is too small")
        if self.request_verbatim_max_tokens < 0:
            raise ContinuityError("Request verbatim token threshold cannot be negative")
        if self.request_summary_output_tokens < 64 or self.response_summary_output_tokens < 64:
            raise ContinuityError("Continuity summary output allowance must be at least 64 tokens")
        if self.response_chunk_target_tokens < 256 or self.request_chunk_target_tokens < 256:
            raise ContinuityError("Continuity request/response chunk target is too small")
        if self.response_verbatim_max_tokens < 0:
            raise ContinuityError("Response verbatim threshold cannot be negative")
        if self.max_tasks < 1 or self.max_events_per_task < 1:
            raise ContinuityError("Continuity record limits must be positive")


def _json_text(value: Any, label: str) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ContinuityError(f"{label} must be JSON-serializable") from exc


def _as_text(value: Any, label: str) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (dict, list, int, float, bool)):
        return _json_text(value, label)
    raise ContinuityError(f"{label} must be text or JSON data")


def _split_by_tokens(text: str, max_tokens: int, token_count: TokenCounter) -> list[str]:
    if token_count(text) <= max_tokens:
        return [text]
    output: list[str] = []
    remaining = text
    while remaining:
        if token_count(remaining) <= max_tokens:
            output.append(remaining)
            break
        lo, hi, best = 1, len(remaining), 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if token_count(remaining[:mid]) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if best <= 0:
            raise ContinuityError("Tokenizer could not split continuity content within its budget")
        boundary = max(
            remaining.rfind("\n\n", 0, best),
            remaining.rfind("\n", 0, best),
            remaining.rfind(" ", 0, best),
        )
        if boundary >= int(best * 0.65):
            best = boundary
        piece = remaining[:best].strip()
        if piece:
            output.append(piece)
        remaining = remaining[best:].lstrip()
    return output


def validate_raw_ledger(raw: Mapping[str, Any], config: ContinuityCompactionConfig) -> dict[str, Any]:
    """Validate the browser-captured schema without interpreting task completion."""
    if not isinstance(raw, Mapping):
        raise ContinuityError("continuity_ledger must be an object")
    schema_version = int(raw.get("schema_version", 1))
    if schema_version != 1:
        raise ContinuityError(f"Unsupported continuity ledger schema version: {schema_version}")
    conversation_id = str(raw.get("conversation_id") or raw.get("ledger_id") or "").strip()
    if not conversation_id:
        raise ContinuityError("continuity ledger is missing conversation_id")
    tasks = raw.get("tasks")
    if not isinstance(tasks, list):
        raise ContinuityError("continuity ledger tasks must be an array")
    if len(tasks) > config.max_tasks:
        raise ContinuityError(f"Continuity ledger contains {len(tasks)} tasks; limit is {config.max_tasks}")

    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(tasks):
        if not isinstance(item, Mapping):
            raise ContinuityError(f"continuity_ledger.tasks[{index}] must be an object")
        task_id = str(item.get("task_id") or "").strip()
        if not task_id:
            raise ContinuityError(f"continuity_ledger.tasks[{index}] is missing task_id")
        if task_id in seen:
            raise ContinuityError(f"Duplicate continuity task_id: {task_id}")
        seen.add(task_id)

        request_raw = item.get("request")
        if isinstance(request_raw, str):
            request_text = request_raw
            request_ref = str(item.get("request_ref") or f"{task_id}.REQUEST")
            request_representation = "verbatim"
            original_token_count = None
        elif isinstance(request_raw, Mapping):
            request_text = _as_text(request_raw.get("content", request_raw.get("text", "")), f"task {task_id} request")
            request_ref = str(request_raw.get("archive_ref") or request_raw.get("original_ref") or f"{task_id}.REQUEST")
            request_representation = str(request_raw.get("representation") or "verbatim")
            original_token_count = request_raw.get("original_token_count")
        else:
            raise ContinuityError(f"Task {task_id} request must be an object or string")
        if not request_text.strip():
            raise ContinuityError(f"Task {task_id} has an empty request; refusing to create an unqueryable task record")

        events_raw = item.get("events", item.get("response_events", []))
        if events_raw is None:
            events_raw = []
        if not isinstance(events_raw, list):
            raise ContinuityError(f"Task {task_id} events must be an array")
        if len(events_raw) > config.max_events_per_task:
            raise ContinuityError(f"Task {task_id} exceeds the event limit")
        events: list[dict[str, str]] = []
        for event_index, event in enumerate(events_raw):
            if not isinstance(event, Mapping):
                raise ContinuityError(f"Task {task_id} event {event_index} must be an object")
            kind = str(event.get("kind") or event.get("type") or "response").strip()[:64]
            event_id = str(event.get("event_id") or f"{task_id}.EVENT.{event_index + 1}")
            content_value = event.get("content", event.get("data", ""))
            content = _as_text(content_value, f"task {task_id} event {event_index} content")
            if content.strip():
                events.append({"event_id": event_id, "kind": kind, "content": content})

        previous_response = item.get("response")
        if previous_response is not None and not isinstance(previous_response, Mapping):
            raise ContinuityError(f"Task {task_id} prior response summary must be an object")
        previous_response_obj = dict(previous_response or {})

        # A model-authored plan is application-owned execution state. Preserve
        # it opaquely (including step ids, status, dependencies, focus refs and
        # revisions); never pass it through an LLM summarizer or reconstruct it
        # from transcript prose. A JSON round-trip both validates serializability
        # and detaches it from caller-owned mutable objects without dropping keys.
        plan_obj = None
        plan_ref = str(item.get("plan_ref") or "").strip()
        plan_sha256 = str(item.get("plan_sha256") or "").strip().lower()
        plan_step_count = item.get("plan_step_count")
        plan_raw = item.get("plan")
        if plan_raw is not None:
            if not isinstance(plan_raw, Mapping):
                raise ContinuityError(f"Task {task_id} plan must be an object")
            if not isinstance(plan_raw.get("steps"), list):
                raise ContinuityError(f"Task {task_id} plan.steps must be an array")
            try:
                canonical_plan = _json_text(dict(plan_raw), f"Task {task_id} plan")
                plan_obj = json.loads(canonical_plan)
            except (TypeError, ValueError) as exc:
                raise ContinuityError(f"Task {task_id} plan must be JSON-serializable") from exc
            plan_ref = plan_ref or f"conversation:{conversation_id}:task:{task_id}:plan"
            plan_sha256 = hashlib.sha256(canonical_plan.encode("utf-8")).hexdigest()
            plan_step_count = len(plan_obj["steps"])
        elif plan_ref:
            # Recompaction can receive only the plan pointer. Preserve it across
            # profiles; Lite verifies and rehydrates the full plan from IndexedDB.
            if len(plan_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in plan_sha256):
                raise ContinuityError(f"Task {task_id} plan_sha256 must be a lowercase SHA-256 digest")
            if isinstance(plan_step_count, bool) or not isinstance(plan_step_count, int) or plan_step_count < 0:
                raise ContinuityError(f"Task {task_id} plan_step_count must be a non-negative integer")

        task_state = str(item.get("task_state") or "unassessed")[:48]
        execution_raw = item.get("execution")
        execution = None
        if execution_raw is not None:
            if not isinstance(execution_raw, Mapping):
                raise ContinuityError(f"Task {task_id} execution state must be an object")
            mode = str(execution_raw.get("mode") or "")
            status = str(execution_raw.get("status") or "")
            if mode != "autonomous":
                raise ContinuityError(f"Task {task_id} has unsupported execution mode {mode!r}")
            if status not in {"active", "paused_for_compaction", "completed", "superseded"}:
                raise ContinuityError(f"Task {task_id} has invalid autonomous execution status {status!r}")

            def _bounded_seconds(field: str, *, allow_zero: bool) -> int:
                raw_value = execution_raw.get(field)
                if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                    raise ContinuityError(f"Task {task_id} execution.{field} must be a number")
                value = float(raw_value)
                if not (value >= 0 if allow_zero else value > 0) or value > 30 * 86400:
                    raise ContinuityError(f"Task {task_id} execution.{field} is outside the supported range")
                return int(value)

            requested_duration = _bounded_seconds("requested_duration_seconds", allow_zero=False)
            remaining_duration = _bounded_seconds("remaining_seconds", allow_zero=True)
            resume_count_raw = execution_raw.get("resume_count", 0)
            if isinstance(resume_count_raw, bool) or not isinstance(resume_count_raw, int) or resume_count_raw < 0:
                raise ContinuityError(f"Task {task_id} execution.resume_count must be a non-negative integer")
            execution = {
                "mode": mode,
                "status": status,
                "requested_duration_seconds": requested_duration,
                "remaining_seconds": remaining_duration,
                "started_at": str(execution_raw.get("started_at") or "")[:80],
                "active_started_at": str(execution_raw.get("active_started_at") or "")[:80],
                "paused_at": str(execution_raw.get("paused_at") or "")[:80],
                "last_activity_at": str(execution_raw.get("last_activity_at") or "")[:80],
                "last_resumed_at": str(execution_raw.get("last_resumed_at") or "")[:80],
                "resume_count": resume_count_raw,
                "detection": str(execution_raw.get("detection") or "")[:96],
            }
        normalized_task = {
            "task_id": task_id,
            "created_at": str(item.get("created_at") or ""),
            "updated_at": str(item.get("updated_at") or ""),
            "task_state": task_state,
            "request": {
                "representation": request_representation,
                "content": request_text,
                "archive_ref": request_ref,
                "original_token_count": original_token_count,
            },
            "prior_response": previous_response_obj,
            "events": events,
            "related_task_ids": [str(x) for x in item.get("related_task_ids", []) if isinstance(x, (str, int))],
        }
        if execution is not None:
            normalized_task["execution"] = execution
        if plan_obj is not None:
            normalized_task["plan"] = plan_obj
        if plan_ref:
            normalized_task["plan_ref"] = plan_ref
            normalized_task["plan_sha256"] = plan_sha256
            normalized_task["plan_step_count"] = int(plan_step_count)
        normalized.append(normalized_task)

    active_task_id = str(raw.get("active_task_id") or "").strip()
    if active_task_id and active_task_id not in seen:
        # An active id must refer to a record. Do not silently clear a broken link.
        raise ContinuityError(f"active_task_id {active_task_id!r} does not reference a ledger task")
    topics = raw.get("topics", [])
    if not isinstance(topics, list):
        raise ContinuityError("continuity ledger topics must be an array")
    _json_text(topics, "continuity ledger topics")

    # Context Focus recovery metadata is also application-owned. It contains
    # durable references/hashes for offloaded tasks and the active focus id.
    # Losing either field during compaction breaks later verification and can
    # cause Lite to rediscover or re-offload already archived work.
    offloaded_tasks_raw = raw.get("offloaded_tasks", [])
    if offloaded_tasks_raw is None:
        offloaded_tasks_raw = []
    if not isinstance(offloaded_tasks_raw, list):
        raise ContinuityError("continuity ledger offloaded_tasks must be an array")
    _json_text(offloaded_tasks_raw, "continuity ledger offloaded_tasks")
    offloaded_tasks = json.loads(_json_text(offloaded_tasks_raw, "continuity ledger offloaded_tasks"))
    context_focus_raw = raw.get("context_focus")
    context_focus = None
    if context_focus_raw is not None:
        if not isinstance(context_focus_raw, Mapping):
            raise ContinuityError("continuity ledger context_focus must be an object")
        context_focus = json.loads(_json_text(dict(context_focus_raw), "continuity ledger context_focus"))

    return {
        "schema_version": 1,
        "conversation_id": conversation_id,
        "revision": max(0, int(raw.get("revision", 0) or 0)),
        "active_task_id": active_task_id,
        "tasks": normalized,
        "topics": topics,
        "offloaded_tasks": offloaded_tasks,
        **({"context_focus": context_focus} if context_focus is not None else {}),
    }


def _response_source(events: list[dict[str, str]], prior: Mapping[str, Any]) -> tuple[str, list[str]]:
    chunks: list[str] = []
    refs: list[str] = []
    prior_summary = str(prior.get("summary") or "").strip()
    if prior_summary or prior:
        # Exact event identifiers are carried separately as an archive pointer
        # plus digest; repeating a long UUID list inside the model prompt burns
        # context without helping it interpret the evidence.
        prior_for_prompt = dict(prior)
        prior_event_refs = prior_for_prompt.pop("source_event_refs", [])
        for metadata_key in (
            "source_event_refs_ref", "source_event_refs_sha256",
            "source_event_ref_count", "source_event_count",
        ):
            prior_for_prompt.pop(metadata_key, None)
        chunks.append(
            "[PREVIOUS COMPACTED RESULT RECORD — preserve its conclusions and evidence; "
            "integrate only new information from subsequent events]\n" +
            _json_text(prior_for_prompt, "previous task response")
        )
        refs.extend(str(x) for x in prior_event_refs if isinstance(x, str))
    for event_index, event in enumerate(events, 1):
        refs.append(event["event_id"])
        chunks.append(f"[EVENT {event_index} KIND={event['kind']}]\n{event['content']}")
    return "\n\n".join(chunks), refs


def _bounded_items(value: Any, *, max_items: int = 24) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value[:max_items] if isinstance(item, (str, int, float))]


def _source_event_reference_metadata(
    conversation_id: str,
    task_id: str,
    prior: Mapping[str, Any],
    events: list[dict[str, str]],
    event_refs: list[str],
) -> dict[str, Any]:
    """Keep event provenance without copying hundreds of UUIDs into the prompt.

    Exact event IDs and payloads remain in Lite's original IndexedDB ledger and
    immutable transcript archive. The compact checkpoint carries a stable
    archive locator, count and digest. If another compaction appends events, the
    digest is chained to the previous digest rather than expanding the list.
    """
    previous_digest = str(prior.get("source_event_refs_sha256") or "").strip().lower()
    previous_ref_count = prior.get("source_event_ref_count")
    previous_refs = prior.get("source_event_refs", [])
    if isinstance(previous_refs, list):
        previous_refs = list(dict.fromkeys(str(value) for value in previous_refs if isinstance(value, str)))
    else:
        previous_refs = []
    if isinstance(previous_ref_count, bool) or not isinstance(previous_ref_count, int):
        previous_ref_count = len(previous_refs) if previous_refs else int(prior.get("source_event_count", 0) or 0)
    appended_refs = list(dict.fromkeys(
        str(event.get("event_id")) for event in events
        if isinstance(event, Mapping) and str(event.get("event_id") or "").strip()
    ))

    if previous_digest and not appended_refs:
        digest = previous_digest
        ref_count = previous_ref_count
    elif previous_digest:
        material = _json_text({
            "previous_sha256": previous_digest,
            "previous_count": previous_ref_count,
            "appended_event_ids": appended_refs,
        }, f"task {task_id} event-reference digest chain")
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
        ref_count = previous_ref_count + len(appended_refs)
    else:
        combined = list(dict.fromkeys(previous_refs + [str(value) for value in event_refs if isinstance(value, str)]))
        if not combined:
            return {}
        material = _json_text(combined, f"task {task_id} event references")
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
        ref_count = len(combined)

    return {
        "source_event_refs_ref": f"conversation:{conversation_id}:task:{task_id}:events",
        "source_event_refs_sha256": digest,
        "source_event_ref_count": int(ref_count),
    }


def _compact_optional_ledger_fields(compacted: dict[str, Any], *, omit_reference_index: bool = False) -> int:
    """Omit only empty or mechanically derivable fields; never remove task data.

    Per-task request_ref/result_ref remain present. The top-level references
    array is a duplicate index and may be omitted as a last-resort, lossless
    size optimization because both references are derivable from each task_id.
    """
    omitted = 0
    empty_response_lists = (
        "facts", "conclusions", "open_questions", "pending_tasks",
        "completed_tasks", "evidence_refs", "tool_results", "warnings",
        "source_event_refs",
    )
    for task in compacted.get("tasks", []):
        if not isinstance(task, dict):
            continue
        for key in ("created_at", "updated_at", "related_task_ids"):
            value = task.get(key)
            if value == "" or value == [] or value is None:
                task.pop(key, None)
                omitted += 1
        response = task.get("response")
        if isinstance(response, dict):
            for key in empty_response_lists:
                if response.get(key) == []:
                    response.pop(key, None)
                    omitted += 1
            if response.get("source_event_count") == 0:
                response.pop("source_event_count", None)
                omitted += 1
    if compacted.get("topics") == []:
        compacted.pop("topics", None)
        omitted += 1
    if omit_reference_index and isinstance(compacted.get("references"), list):
        # This index duplicates request_ref/result_ref stored on every task.
        compacted.pop("references", None)
        omitted += 1
        compacted.setdefault("compaction", {})["redundant_reference_index_omitted"] = True
    return omitted


def compact_continuity_ledger(
    raw_ledger: Mapping[str, Any],
    token_count: TokenCounter,
    summarize: SummaryGenerator,
    config: ContinuityCompactionConfig,
    *,
    recompact_existing: bool = False,
    compression_profile: str = "standard",
    summarize_many: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    allow_over_budget: bool = False,
) -> dict[str, Any]:
    """Produce independent request and result entries for every captured task.

    Requests below the verbatim threshold remain exact. Larger requests are
    summarized independently from their associated result. Result events are
    summarized separately and never merged with request text. Task lifecycle
    state is copied from the application ledger and is never model-inferred.
    """
    config.validate()
    ledger = validate_raw_ledger(raw_ledger, config)
    task_outputs: list[dict[str, Any]] = []
    summarized_requests = 0
    summarized_results = 0
    verbatim_results = 0
    reused_results = 0

    # Plan all long assistant/tool-result chunks before summarization. When a
    # batch summarizer is available, unrelated task results can share one model
    # call while retaining strict per-task identities and separate outputs.
    # The original source remains in the immutable archive; event references
    # are attached deterministically and never generated by the model.
    response_plans: dict[str, dict[str, Any]] = {}
    response_jobs: list[dict[str, Any]] = []
    for task in ledger["tasks"]:
        task_id = task["task_id"]
        prior = task["prior_response"]
        response_text, event_refs = _response_source(task["events"], prior)
        plan: dict[str, Any] = {
            "prior": prior,
            "response_text": response_text,
            "event_refs": event_refs,
            "mode": "empty",
            "chunks": [],
            "job_ids": [],
        }
        if not task["events"] and prior and (
            not recompact_existing or token_count(response_text) <= config.response_verbatim_max_tokens
        ):
            plan["mode"] = "reuse"
        elif response_text.strip() and token_count(response_text) <= config.response_verbatim_max_tokens:
            plan["mode"] = "verbatim"
        elif response_text.strip():
            plan["mode"] = "summarize"
            chunks = _split_by_tokens(response_text, config.response_chunk_target_tokens, token_count)
            plan["chunks"] = chunks
            for part_no, part in enumerate(chunks, 1):
                job_id = f"{task_id}:result:{part_no:05d}"
                label = f"task {task_id} assistant results and tool evidence part {part_no}/{len(chunks)}"
                plan["job_ids"].append(job_id)
                response_jobs.append({
                    "id": job_id,
                    "task_id": task_id,
                    "text": part,
                    "label": label,
                    "phase": "TASK-RESULT-MAP",
                    "output_tokens": config.response_summary_output_tokens,
                })
        else:
            plan["mode"] = "reuse_empty"
        response_plans[task_id] = plan

    batched_response_summaries: dict[str, dict[str, Any]] = {}
    if response_jobs and summarize_many is not None:
        # The batch adapter itself isolates malformed groups and falls back to
        # the established per-item adaptive summarizer. Let unrecoverable
        # failures propagate; partial artifacts have already been persisted.
        batch_results = summarize_many(response_jobs)
        if isinstance(batch_results, list):
            for job, result in zip(response_jobs, batch_results):
                if isinstance(result, dict):
                    batched_response_summaries[job["id"]] = result

    for task in ledger["tasks"]:
        task_id = task["task_id"]
        request_text = task["request"]["content"]
        request_tokens = token_count(request_text)
        already_summarized = task["request"].get("representation") == "summarized"
        stored_original_tokens = task["request"].get("original_token_count")
        if request_tokens <= config.request_verbatim_max_tokens and not already_summarized:
            request_out = {
                "representation": "verbatim",
                "content": request_text,
                "original_token_count": request_tokens,
                "original_ref": task["request"]["archive_ref"],
            }
        elif already_summarized and (
            not recompact_existing or request_tokens <= config.request_verbatim_max_tokens
        ):
            request_out = {
                "representation": "summarized",
                "content": request_text,
                "original_token_count": int(stored_original_tokens or request_tokens),
                "original_ref": task["request"]["archive_ref"],
            }
        else:
            request_parts = _split_by_tokens(request_text, config.request_chunk_target_tokens, token_count)
            request_summaries: list[dict[str, Any]] = []
            request_source_label = "previous compacted request summary" if already_summarized else "original user request"
            for part_no, part in enumerate(request_parts, 1):
                phase = "REQUEST" if len(request_parts) == 1 else "REQUEST-MAP"
                request_summaries.append(summarize(
                    part,
                    f"task {task_id} {request_source_label} part {part_no}/{len(request_parts)}",
                    phase,
                    config.request_summary_output_tokens,
                ))
            level = 0
            while len(request_summaries) > 1:
                level += 1
                if level > 8:
                    raise ContinuityError(f"Task {task_id} request summaries exceed maximum reduce depth")
                reduced_request = summarize(
                    _json_text(request_summaries, f"task {task_id} request summary group"),
                    f"task {task_id} request summaries",
                    f"REQUEST-REDUCE-{level}",
                    config.request_summary_output_tokens,
                )
                request_summaries = [reduced_request]
            request_out = {
                "representation": "summarized",
                "content": request_summaries[0]["summary"],
                "original_token_count": int(stored_original_tokens or request_tokens) if already_summarized else request_tokens,
                "original_ref": task["request"]["archive_ref"],
            }
            summarized_requests += 1

        prior = task["prior_response"]
        response_plan = response_plans[task_id]
        response_text = response_plan["response_text"]
        event_refs = response_plan["event_refs"]
        if response_plan["mode"] == "reuse":
            # Reuse previous compacted results by default. Under compact/dense
            # recovery profiles, re-summarize larger prior results so an old
            # ledger can shrink further without dropping task records or refs.
            response_out = {
                "summary": str(prior.get("summary") or ""),
                "facts": _bounded_items(prior.get("facts")),
                "conclusions": _bounded_items(prior.get("conclusions")),
                "open_questions": _bounded_items(prior.get("open_questions")),
                "pending_tasks": _bounded_items(prior.get("pending_tasks")),
                "completed_tasks": _bounded_items(prior.get("completed_tasks")),
                "evidence_refs": _bounded_items(prior.get("evidence_refs")),
                "tool_results": _bounded_items(prior.get("tool_results")),
                "warnings": _bounded_items(prior.get("warnings")),
                **_source_event_reference_metadata(ledger["conversation_id"], task_id, prior, task["events"], event_refs),
                "source_event_count": int(prior.get("source_event_count", 0) or 0) + len(task["events"]),
                "representation": str(prior.get("representation") or "summarized"),
            }
            reused_results += 1
        elif response_plan["mode"] == "verbatim":
            # Tiny assistant/tool responses are already compact. Preserve them
            # exactly instead of invoking the model for a no-op summary.
            response_out = {
                "summary": response_text,
                "facts": [],
                "conclusions": [],
                "open_questions": [],
                "pending_tasks": [],
                "completed_tasks": [],
                "evidence_refs": [],
                "tool_results": [],
                "warnings": [],
                **_source_event_reference_metadata(ledger["conversation_id"], task_id, prior, task["events"], event_refs),
                "source_event_count": int(prior.get("source_event_count", 0) or 0) + len(task["events"]),
                "representation": "verbatim",
            }
            verbatim_results += 1
        elif response_plan["mode"] == "summarize":
            chunks = response_plan["chunks"]
            response_summaries: list[dict[str, Any]] = []
            for part_no, part in enumerate(chunks, 1):
                job_id = response_plan["job_ids"][part_no - 1]
                batched = batched_response_summaries.get(job_id)
                if batched is not None:
                    response_summaries.append(batched)
                else:
                    response_summaries.append(summarize(
                        part,
                        f"task {task_id} assistant results and tool evidence part {part_no}/{len(chunks)}",
                        "TASK-RESULT-MAP",
                        config.response_summary_output_tokens,
                    ))
            level = 0
            while len(response_summaries) > 1:
                level += 1
                if level > 8:
                    raise ContinuityError(f"Task {task_id} result summaries exceed maximum reduce depth")
                reduced: list[dict[str, Any]] = []
                group: list[dict[str, Any]] = []
                group_tokens = 0
                for summary in response_summaries:
                    text = _json_text(summary, f"task {task_id} response summary")
                    count = token_count(text)
                    if group and group_tokens + count > config.response_chunk_target_tokens:
                        reduced.append(summarize(
                            _json_text(group, f"task {task_id} response reduce group"),
                            f"task {task_id} response summaries",
                            f"TASK-RESULT-REDUCE-{level}",
                            config.response_summary_output_tokens,
                        ))
                        group, group_tokens = [], 0
                    group.append(summary)
                    group_tokens += count
                if group:
                    reduced.append(summarize(
                        _json_text(group, f"task {task_id} response reduce group"),
                        f"task {task_id} response summaries",
                        f"TASK-RESULT-REDUCE-{level}",
                        config.response_summary_output_tokens,
                    ))
                if len(reduced) >= len(response_summaries):
                    raise ContinuityError(f"Task {task_id} result reduction did not shrink")
                response_summaries = reduced
            result = response_summaries[0]
            response_out = {
                "summary": result["summary"],
                "facts": _bounded_items(result.get("facts")),
                "conclusions": _bounded_items(result.get("decisions")),
                "open_questions": _bounded_items(result.get("open_questions")),
                "pending_tasks": _bounded_items(result.get("pending_tasks")),
                "completed_tasks": _bounded_items(result.get("completed_tasks")),
                "evidence_refs": _bounded_items(result.get("evidence_refs")),
                "tool_results": _bounded_items(result.get("tool_results")),
                "warnings": _bounded_items(result.get("warnings")),
                **_source_event_reference_metadata(ledger["conversation_id"], task_id, prior, task["events"], event_refs),
                "source_event_count": int(prior.get("source_event_count", 0) or 0) + len(task["events"]),
                "representation": "summarized",
            }
            summarized_results += 1
        else:
            response_out = {
                "summary": str(prior.get("summary") or ""),
                "facts": _bounded_items(prior.get("facts")),
                "conclusions": _bounded_items(prior.get("conclusions")),
                "open_questions": _bounded_items(prior.get("open_questions")),
                "pending_tasks": _bounded_items(prior.get("pending_tasks")),
                "completed_tasks": _bounded_items(prior.get("completed_tasks")),
                "evidence_refs": _bounded_items(prior.get("evidence_refs")),
                "tool_results": _bounded_items(prior.get("tool_results")),
                "warnings": _bounded_items(prior.get("warnings")),
                **_source_event_reference_metadata(ledger["conversation_id"], task_id, prior, task["events"], event_refs),
                "source_event_count": int(prior.get("source_event_count", 0) or 0) + len(task["events"]),
                "representation": str(prior.get("representation") or "summarized"),
            }

        task_output = {
            "task_id": task_id,
            "created_at": task["created_at"],
            "updated_at": task["updated_at"],
            # This is application-provided bookkeeping. The summarizer cannot
            # declare a task completed or change its lifecycle state.
            "task_state": task["task_state"],
            "request_ref": f"{task_id}.REQUEST",
            "result_ref": f"{task_id}.RESULT",
            "request": request_out,
            "response": response_out,
            "related_task_ids": task["related_task_ids"],
        }
        if task.get("plan_ref"):
            # Full plan state remains in Lite's independently verified IndexedDB.
            # The model-visible checkpoint carries only a digest-bearing pointer;
            # Lite rehydrates the plan before continuation or further task work.
            task_output["plan_ref"] = task["plan_ref"]
            task_output["plan_sha256"] = task["plan_sha256"]
            task_output["plan_step_count"] = task["plan_step_count"]
        # Autonomous execution control is application-owned metadata, not an
        # LLM-inferred task status. Preserve it verbatim through compaction.
        if task.get("execution") is not None:
            task_output["execution"] = dict(task["execution"])
        task_outputs.append(task_output)

    compacted = {
        "schema_version": 1,
        "conversation_id": ledger["conversation_id"],
        "revision": ledger["revision"],
        "active_task_id": ledger["active_task_id"],
        "usage_instructions": [
            "Each task is an independent request/result pair identified by task_id.",
            "Use task_id.REQUEST to retrieve only the user's request representation.",
            "Use task_id.RESULT to retrieve only the corresponding assistant conclusions and evidence.",
            "If request.representation is summarized, the original wording remains in the immutable session archive at original_ref.",
            "Do not infer task completion from the summary; task_state is application-owned.",
            "The full model-authored plan is authoritative application state in Lite IndexedDB, not prose to summarize. plan_ref and plan_sha256 identify it; Lite verifies and rehydrates it before continuation.",
            "Exact source event IDs and payloads remain in the immutable browser archive; source_event_refs_ref and source_event_refs_sha256 identify that provenance without repeating UUIDs here.",
            "When context_focus_state_externalized is true, the verified Context Focus manifest is carried once in top-level checkpoint metadata, not duplicated here.",
            "Do not merge requests or results from different task_ids unless the user explicitly asks for a cross-task synthesis.",
            "Missing optional arrays mean empty; per-task request_ref/result_ref remain canonical if the top-level references index is omitted."
        ],
        "tasks": task_outputs,
        "topics": ledger["topics"],
        **({
            "offloaded_tasks": ledger.get("offloaded_tasks", []),
            **({"context_focus": ledger["context_focus"]} if "context_focus" in ledger else {}),
        } if not config.externalize_context_focus_state else {}),
        "references": [
            {"ref": task["task_id"] + ".REQUEST", "task_id": task["task_id"], "kind": "request"}
            for task in task_outputs
        ] + [
            {"ref": task["task_id"] + ".RESULT", "task_id": task["task_id"], "kind": "result"}
            for task in task_outputs
        ],
        "compaction": {
            "request_representation": "verbatim-or-independent-summary",
            "result_representation": "independent-summary",
            "task_count": len(task_outputs),
            "summarized_request_count": summarized_requests,
            "summarized_result_count": summarized_results,
            "verbatim_result_count": verbatim_results,
            "reused_result_count": reused_results,
            "request_chunk_target_tokens": config.request_chunk_target_tokens,
            "response_chunk_target_tokens": config.response_chunk_target_tokens,
            "response_verbatim_max_tokens": config.response_verbatim_max_tokens,
            "ledger_token_budget": config.ledger_token_budget,
            "compression_profile": str(compression_profile or "standard"),
            "recompacted_existing_summaries": bool(recompact_existing),
            "task_state_is_model_inferred": False,
            "task_plans_externalized_to_lite_indexeddb": True,
            "context_focus_state_externalized": bool(config.externalize_context_focus_state),
            "original_transcript_archived": True,
        },
    }
    # First remove only empty optional fields. This is lossless: omitted list
    # fields mean an empty list, and omitted empty timestamps/relationships carry
    # no information. Keep per-task request_ref/result_ref intact.
    omitted_optional_fields = _compact_optional_ledger_fields(compacted)
    if omitted_optional_fields:
        compacted["compaction"]["empty_optional_fields_omitted"] = omitted_optional_fields

    encoded = _json_text(compacted, "compacted continuity ledger")
    used_tokens = token_count(encoded)

    # If still over budget, omit the top-level reference index. It is fully
    # derivable from each task's task_id, request_ref and result_ref; no task,
    # source-event reference, request, response, or task state is discarded.
    if used_tokens > config.ledger_token_budget:
        _compact_optional_ledger_fields(compacted, omit_reference_index=True)
        encoded = _json_text(compacted, "compacted continuity ledger")
        used_tokens = token_count(encoded)

    if used_tokens > config.ledger_token_budget:
        over_by = used_tokens - config.ledger_token_budget
        if allow_over_budget:
            # The caller may use this complete, loss-preserving candidate as
            # the input to a stricter subsequent compression profile. Returning
            # it is safe because the immutable source archive remains intact;
            # it must not be installed as the final compacted state until the
            # caller verifies that it fits its ledger budget.
            compacted.setdefault("compaction", {})["ledger_budget_overrun_tokens"] = over_by
            compacted["compaction"]["ledger_budget_fitted"] = False
            return compacted
        def _component_tokens(value: Any, label: str) -> int:
            return token_count(_json_text(value, label))

        task_diagnostics: list[dict[str, Any]] = []
        for task in compacted.get("tasks", []):
            if not isinstance(task, dict):
                continue
            task_diagnostics.append({
                "task_id": str(task.get("task_id") or ""),
                "total_tokens": _component_tokens(task, "continuity diagnostic task"),
                "request_tokens": _component_tokens(task.get("request", {}), "continuity diagnostic request"),
                "response_tokens": _component_tokens(task.get("response", {}), "continuity diagnostic response"),
                "metadata_tokens": _component_tokens({
                    key: value for key, value in task.items()
                    if key not in {"request", "response"}
                }, "continuity diagnostic task metadata"),
            })
        task_diagnostics.sort(key=lambda item: item["total_tokens"], reverse=True)
        component_diagnostics = {
            "tasks_total_tokens": _component_tokens(compacted.get("tasks", []), "continuity diagnostic tasks"),
            "requests_total_tokens": _component_tokens(
                [task.get("request", {}) for task in compacted.get("tasks", []) if isinstance(task, dict)],
                "continuity diagnostic requests",
            ),
            "responses_total_tokens": _component_tokens(
                [task.get("response", {}) for task in compacted.get("tasks", []) if isinstance(task, dict)],
                "continuity diagnostic responses",
            ),
            "top_level_tokens": _component_tokens({
                key: value for key, value in compacted.items() if key != "tasks"
            }, "continuity diagnostic top level"),
            "largest_tasks": task_diagnostics[:8],
        }
        breakdown = json.dumps(component_diagnostics, ensure_ascii=False, separators=(",", ":"))
        raise ContinuityError(
            f"Compacted continuity ledger requires {used_tokens} tokens, exceeding its "
            f"{config.ledger_token_budget}-token budget by {over_by} tokens, even after "
            "lossless removal of empty optional fields and the redundant top-level reference index. "
            "No task records or non-empty request/result content were dropped. "
            f"Token breakdown (counts only): {breakdown}"
        )
    compacted.setdefault("compaction", {})["ledger_budget_fitted"] = True
    return compacted


def create_empty_ledger(conversation_id: str) -> dict[str, Any]:
    if not conversation_id:
        raise ContinuityError("conversation_id is required")
    return {
        "schema_version": 1,
        "conversation_id": conversation_id,
        "revision": 0,
        "active_task_id": "",
        "tasks": [],
        "topics": [],
    }

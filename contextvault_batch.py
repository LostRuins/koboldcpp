"""Conservative normalizer for ContextVault's atomic research-batch tool.

Only lossless corrections are performed. Missing required content is never
invented, unsupported enum values are rejected, and source references are not
fabricated or guessed.
"""
from __future__ import annotations

import copy
import re
from typing import Any


class ContextVaultPayloadError(ValueError):
    """A tool payload cannot be made valid without inventing user/model data."""


_TOP_KEYS = {"project_id", "summaries", "findings", "batch_id"}
_SUMMARY_KEYS = {"node_type", "title", "summary", "source_refs", "parent_id", "node_id"}
_FINDING_KEYS = {"title", "conclusion", "evidence_refs", "confidence", "unresolved_questions", "finding_id"}
_NODE_TYPES = {"project", "collection", "document", "section", "topic"}
_CONFIDENCE = {"high", "medium", "low", "unassessed", "disputed"}
_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_PROJECT_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


def _canonicalize_keys(value: Any, allowed: set[str], path: str, changes: list[str]) -> Any:
    if not isinstance(value, dict):
        return value
    out: dict[str, Any] = {}
    seen: dict[str, str] = {}
    lookup = {key.casefold(): key for key in allowed}
    for supplied_key, item in value.items():
        if not isinstance(supplied_key, str):
            raise ContextVaultPayloadError(f"{path} contains a non-string property name.")
        target = lookup.get(supplied_key.casefold(), supplied_key)
        if target in out:
            raise ContextVaultPayloadError(
                f"{path} contains duplicate/colliding properties {seen[target]!r} and {supplied_key!r}; "
                f"only one spelling of {target!r} is allowed."
            )
        out[target] = item
        seen[target] = supplied_key
        if target != supplied_key:
            changes.append(f"{path}.{supplied_key} -> {target}")
    return out


def _require_string(record: dict[str, Any], key: str, path: str, maximum: int) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        actual = "null" if value is None else type(value).__name__
        raise ContextVaultPayloadError(f"{path}.{key} must be a string; received {actual}.")
    value = value.strip()
    if not value:
        raise ContextVaultPayloadError(f"{path}.{key} is required and cannot be empty.")
    if len(value) > maximum:
        raise ContextVaultPayloadError(f"{path}.{key} exceeds {maximum} characters.")
    record[key] = value
    return value


def _normalize_refs(value: Any, path: str, changes: list[str]) -> list[str]:
    if value is None:
        changes.append(f"{path}: null -> []")
        return []
    if isinstance(value, str):
        candidate = value.strip()
        # A single ID can be wrapped safely. Delimited/multi-ID strings are
        # intentionally rejected instead of guessing how they should split.
        if candidate and _ID_RE.fullmatch(candidate) and not re.search(r"[,;\s]", candidate):
            changes.append(f"{path}: single ID string -> one-element array")
            return [candidate]
        raise ContextVaultPayloadError(
            f"{path} must be an array of strings, not a string containing multiple values or separators. "
            "Pass one exact document_id/chunk_id per array element, or [] when no source has been ingested."
        )
    if not isinstance(value, list):
        actual = type(value).__name__
        raise ContextVaultPayloadError(
            f"{path} must be an array of strings, not {actual}. Use [] if no source has been ingested."
        )
    normalized: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            actual = "object/dictionary" if isinstance(item, dict) else type(item).__name__
            raise ContextVaultPayloadError(
                f"{path}[{index}] must be one exact document_id or chunk_id string, not {actual}. "
                "Do not pass document/chunk objects or URLs."
            )
        item = item.strip()
        if not item:
            raise ContextVaultPayloadError(f"{path}[{index}] is empty; remove it or use [].")
        if not _ID_RE.fullmatch(item):
            raise ContextVaultPayloadError(
                f"{path}[{index}] contains characters that are not valid in a ContextVault ID: {item!r}."
            )
        normalized.append(item)
    return normalized


def normalize_contextvault_batch_arguments(arguments: Any) -> tuple[dict[str, Any], list[str]]:
    """Return a corrected copy and a list of lossless corrections.

    Provider-side existence checks remain authoritative. This function only
    normalizes casing and defaults that are explicitly defined by the supplied
    ContextVault implementation.
    """
    if not isinstance(arguments, dict):
        raise ContextVaultPayloadError("tools/call params.arguments must be a JSON object.")

    changes: list[str] = []
    data = _canonicalize_keys(copy.deepcopy(arguments), _TOP_KEYS, "arguments", changes)

    project_id = _require_string(data, "project_id", "arguments", 80) if "project_id" in data else None
    if project_id is None:
        raise ContextVaultPayloadError("arguments.project_id is required; use the exact project_id returned by context_list_projects.")
    if not _PROJECT_RE.fullmatch(project_id):
        raise ContextVaultPayloadError("arguments.project_id may contain only letters, digits, dot, underscore, and hyphen (max 80 characters).")

    # Both properties are required by the FastMCP function signature. One may
    # be empty when only summaries or only findings are being persisted.
    if "summaries" not in data and "findings" in data:
        data["summaries"] = []
        changes.append("arguments.summaries: omitted -> []")
    if "findings" not in data and "summaries" in data:
        data["findings"] = []
        changes.append("arguments.findings: omitted -> []")
    if "summaries" not in data or "findings" not in data:
        raise ContextVaultPayloadError("arguments.summaries and arguments.findings are required arrays; supply [] for the unused record type.")
    if not isinstance(data["summaries"], list) or not isinstance(data["findings"], list):
        raise ContextVaultPayloadError("arguments.summaries and arguments.findings must both be arrays.")
    if not data["summaries"] and not data["findings"]:
        raise ContextVaultPayloadError("At least one summary or finding is required; both arrays cannot be empty.")
    if len(data["summaries"]) + len(data["findings"]) > 100:
        raise ContextVaultPayloadError("A research batch may contain at most 100 summaries and findings combined.")

    summaries: list[dict[str, Any]] = []
    for index, raw in enumerate(data["summaries"]):
        path = f"summaries[{index}]"
        if not isinstance(raw, dict):
            raise ContextVaultPayloadError(f"{path} must be an object.")
        item = _canonicalize_keys(raw, _SUMMARY_KEYS, path, changes)
        node_type = _require_string(item, "node_type", path, 32) if "node_type" in item else None
        if node_type is None:
            raise ContextVaultPayloadError(f"{path}.node_type is required. Allowed lower-case values: project, collection, document, section, topic. Use 'topic' for a subject-level summary; 'summary' is invalid.")
        if node_type.lower() in _NODE_TYPES and node_type != node_type.lower():
            item["node_type"] = node_type.lower()
            changes.append(f"{path}.node_type: {node_type!r} -> {node_type.lower()!r}")
            node_type = node_type.lower()
        if node_type not in _NODE_TYPES:
            raise ContextVaultPayloadError(f"{path}.node_type={node_type!r} is invalid. Allowed values are exactly 'project', 'collection', 'document', 'section', or 'topic'. Use 'topic' for a subject-level summary; 'summary' is invalid.")
        _require_string(item, "title", path, 500)
        _require_string(item, "summary", path, 20000)
        refs = _normalize_refs(item.get("source_refs", []), f"{path}.source_refs", changes)
        item["source_refs"] = refs
        for key in ("parent_id", "node_id"):
            value = item.get(key, "")
            if value is None:
                value = ""
                changes.append(f"{path}.{key}: null -> empty string")
            if not isinstance(value, str):
                raise ContextVaultPayloadError(f"{path}.{key} must be a string.")
            item[key] = value.strip()
        summaries.append(item)

    findings: list[dict[str, Any]] = []
    for index, raw in enumerate(data["findings"]):
        path = f"findings[{index}]"
        if not isinstance(raw, dict):
            raise ContextVaultPayloadError(f"{path} must be an object.")
        item = _canonicalize_keys(raw, _FINDING_KEYS, path, changes)
        _require_string(item, "title", path, 500)
        _require_string(item, "conclusion", path, 20000)
        item["evidence_refs"] = _normalize_refs(item.get("evidence_refs", []), f"{path}.evidence_refs", changes)
        confidence = item.get("confidence", "unassessed")
        if confidence is None:
            confidence = "unassessed"
            changes.append(f"{path}.confidence: null -> 'unassessed'")
        if not isinstance(confidence, str):
            raise ContextVaultPayloadError(f"{path}.confidence must be a string.")
        if confidence.lower() in _CONFIDENCE and confidence != confidence.lower():
            changes.append(f"{path}.confidence: {confidence!r} -> {confidence.lower()!r}")
            confidence = confidence.lower()
        if confidence not in _CONFIDENCE:
            raise ContextVaultPayloadError(f"{path}.confidence={confidence!r} is invalid. Allowed values: high, medium, low, unassessed, disputed.")
        item["confidence"] = confidence
        unresolved = item.get("unresolved_questions", [])
        if unresolved is None:
            unresolved = []
            changes.append(f"{path}.unresolved_questions: null -> []")
        if not isinstance(unresolved, list) or any(not isinstance(question, str) for question in unresolved):
            raise ContextVaultPayloadError(f"{path}.unresolved_questions must be an array of strings.")
        if len(unresolved) > 100:
            raise ContextVaultPayloadError(f"{path}.unresolved_questions may contain at most 100 entries.")
        item["unresolved_questions"] = [question.strip() for question in unresolved if question.strip()]
        finding_id = item.get("finding_id", "")
        if finding_id is None:
            finding_id = ""
            changes.append(f"{path}.finding_id: null -> empty string")
        if not isinstance(finding_id, str):
            raise ContextVaultPayloadError(f"{path}.finding_id must be a string.")
        item["finding_id"] = finding_id.strip()
        findings.append(item)

    batch_id = data.get("batch_id", "")
    if batch_id is None:
        batch_id = ""
        changes.append("arguments.batch_id: null -> empty string")
    if not isinstance(batch_id, str):
        raise ContextVaultPayloadError("arguments.batch_id must be a string.")
    batch_id = batch_id.strip()
    if batch_id and not _ID_RE.fullmatch(batch_id):
        raise ContextVaultPayloadError("arguments.batch_id must contain 1-128 letters, digits, dot, underscore, colon, or hyphen.")

    data["project_id"] = project_id
    data["summaries"] = summaries
    data["findings"] = findings
    data["batch_id"] = batch_id
    return data, changes

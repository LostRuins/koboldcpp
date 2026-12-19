"""Open-world MCP catalog and optional logical capability mappings.

This module extends KoboldCpp's existing MCP connections. Every discovered MCP
server tool remains available regardless of whether it has a logical category
or explicit capability mapping. Mappings add deterministic routing hints and
priority; they are never an allow-list.
"""
from __future__ import annotations

import copy
import hashlib
import re
import threading
from typing import Any, Callable


class MCPConfigurationError(ValueError):
    pass


class MCPCapabilityError(RuntimeError):
    def __init__(self, message: str, *, code: str = "capability_error", details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


_STOP_WORDS = {
    "the", "and", "for", "with", "from", "into", "that", "this", "are", "was", "were", "you", "your", "tool", "tools", "mcp"
}

# Small deterministic synonym groups improve discovery without an embedding
# dependency or another model call. They only broaden candidate retrieval;
# they never authorize or execute a tool.
_DISCOVERY_SYNONYM_GROUPS = (
    frozenset({"search", "find", "discover", "locate", "lookup", "look", "query", "research", "seek"}),
    frozenset({"paper", "papers", "publication", "publications", "article", "articles", "study", "studies", "document", "documents", "source", "sources"}),
    frozenset({"p2p", "peer", "peers", "distributed", "torrent", "torrents"}),
    frozenset({"fetch", "retrieve", "read", "download", "extract", "obtain"}),
)


def _tokens(value: str) -> set[str]:
    return {part for part in re.findall(r"[a-z0-9]{2,}", str(value or "").lower()) if part not in _STOP_WORDS}


def _expand_discovery_tokens(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for group in _DISCOVERY_SYNONYM_GROUPS:
        if expanded.intersection(group):
            expanded.update(group)
    return expanded


def _safe_slug(value: str, limit: int = 30) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value or "")).strip("_-")[:limit]
    return slug or "provider"


class MCPCapabilityRegistry:
    """Registry over the MCP connections already managed by KoboldCpp.

    ``kobold.capabilityMappings`` is optional. All MCP tools are catalogued and
    discoverable whether or not they appear in this mapping.
    """

    API_VERSION = 1
    DISCOVERY_TOOL = "koboldcpp_tool_discover"

    def __init__(self, connections_provider: Callable[[], list[dict[str, Any]]], tool_caller: Callable[[str, str, dict[str, Any]], Any]):
        self._connections_provider = connections_provider
        self._tool_caller = tool_caller
        self._lock = threading.RLock()
        self._config: dict[str, Any] = {}
        self._mappings: dict[str, list[dict[str, Any]]] = {}
        self._last_export: dict[str, dict[str, Any]] = {}
        self._last_aliases: dict[str, dict[str, str]] = {}
        self._discovery_name = self.DISCOVERY_TOOL

    def configure(self, kobold_config: Any = None) -> dict[str, Any]:
        config = kobold_config if isinstance(kobold_config, dict) else {}
        # Accept the earlier draft spelling for compatibility, but write/document
        # capabilityMappings as the canonical key.
        raw = config.get("capabilityMappings", config.get("capabilities", {}))
        if not isinstance(raw, dict):
            raise MCPConfigurationError("kobold.capabilityMappings must be an object")
        mappings: dict[str, list[dict[str, Any]]] = {}
        for capability, route_value in raw.items():
            capability = str(capability).strip()
            if not capability:
                continue
            routes = [route_value] if isinstance(route_value, dict) else route_value
            if not isinstance(routes, list):
                raise MCPConfigurationError(f"kobold.capabilityMappings.{capability} must be an object or array")
            normalized = []
            for index, route in enumerate(routes):
                if not isinstance(route, dict):
                    raise MCPConfigurationError(f"kobold.capabilityMappings.{capability}[{index}] must be an object")
                server, tool = str(route.get("server", "")).strip(), str(route.get("tool", "")).strip()
                if not server or not tool:
                    raise MCPConfigurationError(f"kobold.capabilityMappings.{capability}[{index}] requires server and tool")
                priority = route.get("priority", 0)
                if isinstance(priority, bool) or not isinstance(priority, int) or not -10000 <= priority <= 10000:
                    raise MCPConfigurationError(f"kobold.capabilityMappings.{capability}[{index}].priority must be an integer from -10000 to 10000")
                enabled = route.get("enabled", True)
                if not isinstance(enabled, bool):
                    raise MCPConfigurationError(f"kobold.capabilityMappings.{capability}[{index}].enabled must be boolean")
                defaults = route.get("argumentDefaults", {})
                argmap = route.get("argumentMap", {})
                if not isinstance(defaults, dict) or not isinstance(argmap, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in argmap.items()):
                    raise MCPConfigurationError(f"kobold.capabilityMappings.{capability}[{index}] has invalid argumentDefaults/argumentMap")
                normalized.append({
                    "server": server,
                    "tool": tool,
                    "route_id": self._route_id(server, tool),
                    "mapping_id": str(route.get("id") or self._route_id(server, tool)),
                    "priority": priority,
                    "enabled": enabled,
                    "argument_defaults": copy.deepcopy(defaults),
                    "argument_map": dict(argmap),
                    "description": str(route.get("description", "")),
                })
            mappings[capability] = sorted(normalized, key=lambda item: (-item["priority"], item["server"], item["tool"]))
        with self._lock:
            self._config = copy.deepcopy(config)
            self._mappings = mappings
            self._last_export = {}
            self._last_aliases = {}
        return self.describe()

    def _connections(self) -> list[dict[str, Any]]:
        try:
            return list(self._connections_provider() or [])
        except Exception:
            return []

    def context_management_policy(self) -> dict[str, Any]:
        with self._lock:
            value = self._config.get("contextManagement", {})
            return copy.deepcopy(value) if isinstance(value, dict) else {}

    def configured(self, capability: str) -> bool:
        with self._lock:
            return bool(self._mappings.get(str(capability), []))

    @staticmethod
    def _schema(tool: dict[str, Any]) -> dict[str, Any]:
        schema = tool.get("inputSchema", tool.get("input_schema", {}))
        return copy.deepcopy(schema) if isinstance(schema, dict) else {"type": "object", "properties": {}}

    @staticmethod
    def _route_id(server: str, tool: str) -> str:
        return f"{server}::{tool}"

    def inventory(self, include_schemas: bool = True) -> dict[str, Any]:
        connections = self._connections()
        records: list[dict[str, Any]] = []
        provider_summaries: list[dict[str, Any]] = []
        for conn in connections:
            server_name = str(conn.get("name", "")).strip()
            provider_tools = conn.get("tools", []) if isinstance(conn.get("tools"), list) else []
            provider_summaries.append({
                "server": server_name,
                "discovery_status": str(conn.get("discovery_status", "unknown")),
                "last_error": str(conn.get("last_error", "") or ""),
                "tool_count": len([tool for tool in provider_tools if isinstance(tool, dict) and isinstance(tool.get("name"), str)]),
                "server_info": copy.deepcopy(conn.get("server_info", {})) if isinstance(conn.get("server_info"), dict) else {},
            })
        for conn in connections:
            server = str(conn.get("name", "")).strip()
            if not server:
                continue
            for tool in conn.get("tools", []) if isinstance(conn.get("tools"), list) else []:
                if not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or not tool["name"].strip():
                    continue
                original = str(tool["name"])
                records.append({
                    "server": server,
                    "tool": original,
                    "route_id": self._route_id(server, original),
                    "description": str(tool.get("description", "") or ""),
                    "inputSchema": self._schema(tool) if include_schemas else None,
                    "outputSchema": copy.deepcopy(tool.get("outputSchema")) if include_schemas and isinstance(tool.get("outputSchema"), dict) else None,
                    "raw": copy.deepcopy(tool),
                })
        with self._lock:
            mappings = copy.deepcopy(self._mappings)
        mapped: dict[str, list[dict[str, Any]]] = {}
        for capability, routes in mappings.items():
            for route in routes:
                mapped.setdefault(route["route_id"], []).append({"name": capability, "priority": route["priority"], "enabled": route["enabled"]})
        for item in records:
            item["capabilities"] = mapped.get(item["route_id"], [])
            item["classification"] = "mapped" if item["capabilities"] else "unclassified"
            item["mapped_priority"] = max((entry["priority"] for entry in item["capabilities"] if entry["enabled"]), default=0)
            item.pop("raw", None)
        records.sort(key=lambda item: (item["server"].casefold(), item["tool"].casefold()))
        return {
            "api_version": self.API_VERSION,
            "open_world": True,
            "provider_count": len(connections),
            "providers": provider_summaries,
            "tool_count": len(records),
            "unclassified_count": sum(1 for item in records if item["classification"] == "unclassified"),
            "tools": records,
            "capabilities": sorted(mappings),
        }

    def exported_tools(self) -> list[dict[str, Any]]:
        """Export every configured provider tool plus a stable discovery tool.

        Provider tools are never filtered by mappings/classification. Unique
        names remain unchanged except for the reserved built-in discovery name.
        Duplicate names receive deterministic provider-qualified aliases.
        Provider identity metadata is attached to every exported definition.
        """
        connections = self._connections()
        flat: list[tuple[str, dict[str, Any]]] = []
        counts: dict[str, int] = {}
        for conn in connections:
            server = str(conn.get("name", "")).strip()
            for tool in conn.get("tools", []) if isinstance(conn.get("tools"), list) else []:
                if isinstance(tool, dict) and isinstance(tool.get("name"), str) and tool["name"].strip():
                    name = tool["name"].strip()
                    counts[name] = counts.get(name, 0) + 1
                    flat.append((server, tool))

        exported: list[dict[str, Any]] = []
        routes: dict[str, dict[str, str]] = {}
        used_names: set[str] = set()
        with self._lock:
            mappings_snapshot = copy.deepcopy(self._mappings)
        mapped_by_route: dict[str, list[dict[str, Any]]] = {}
        for capability_name, capability_routes in mappings_snapshot.items():
            for mapped_route in capability_routes:
                mapped_by_route.setdefault(mapped_route["route_id"], []).append({
                    "name": capability_name,
                    "priority": mapped_route["priority"],
                    "enabled": mapped_route["enabled"],
                })
        original_names = {str(raw.get("name", "")).strip() for _, raw in flat}
        for server, raw in flat:
            original = str(raw["name"]).strip()
            alias = original
            # Qualify every duplicate, not just the second occurrence. This
            # makes routing independent of mcp.json server order and avoids
            # silently binding an unqualified duplicate to an arbitrary server.
            # The built-in discovery name is reserved as well.
            if counts.get(original, 0) > 1 or alias == self.DISCOVERY_TOOL:
                attempt = 0
                while True:
                    suffix_seed = f"{server}::{original}::{attempt}"
                    suffix = hashlib.sha256(suffix_seed.encode("utf-8")).hexdigest()[:10]
                    candidate_alias = f"mcp_{_safe_slug(server, 20)}_{_safe_slug(original, 24)}_{suffix}"[:128]
                    if candidate_alias not in used_names and candidate_alias not in original_names and candidate_alias != self.DISCOVERY_TOOL:
                        alias = candidate_alias
                        break
                    attempt += 1
            elif alias in used_names:
                # Defensive collision guard for unusual provider/tool names.
                attempt = 0
                while True:
                    suffix = hashlib.sha256(f"{server}::{original}::{attempt}".encode("utf-8")).hexdigest()[:10]
                    candidate_alias = f"mcp_{_safe_slug(server, 20)}_{_safe_slug(original, 24)}_{suffix}"[:128]
                    if candidate_alias not in used_names and candidate_alias not in original_names and candidate_alias != self.DISCOVERY_TOOL:
                        alias = candidate_alias
                        break
                    attempt += 1

            item = copy.deepcopy(raw)
            item["name"] = alias
            meta = item.get("_meta") if isinstance(item.get("_meta"), dict) else {}
            route_id = self._route_id(server, original)
            route_capabilities = mapped_by_route.get(route_id, [])
            meta["koboldcpp"] = {
                "server": server,
                "original_name": original,
                "route_id": route_id,
                "capabilities": route_capabilities,
                "classification": "mapped" if route_capabilities else "unclassified",
            }
            item["_meta"] = meta
            capability_hint = " [capabilities: " + ", ".join(entry["name"] for entry in route_capabilities if entry["enabled"]) + "]" if any(entry["enabled"] for entry in route_capabilities) else ""
            item["description"] = f"[{server}]{capability_hint} {item.get('description', '')}".strip()
            routes[alias] = {"server": server, "tool": original, "route_id": self._route_id(server, original)}
            used_names.add(alias)
            exported.append(item)

        # This name is stable so Lite and other MCP clients can expose it even
        # when the provider catalog is too large for ordinary schema injection.
        exported.append(self.discovery_tool_definition(self.DISCOVERY_TOOL))
        with self._lock:
            self._last_export = routes
            self._last_aliases = {name: value for name, value in routes.items() if name != value["tool"]}
            self._discovery_name = self.DISCOVERY_TOOL
        return exported

    def is_discovery_tool(self, name: str) -> bool:
        with self._lock:
            return str(name) == self._discovery_name

    def discovery_tool_call(self, arguments: Any) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise ValueError("Tool discovery arguments must be an object")
        return self.discover(
            intent=str(arguments.get("intent", "")),
            limit=arguments.get("limit", 10),
            provider=str(arguments.get("provider", "")),
            include_unclassified=True,
        )

    @staticmethod
    def discovery_tool_definition(name: str | None = None) -> dict[str, Any]:
        return {
            "name": name or MCPCapabilityRegistry.DISCOVERY_TOOL,
            "description": (
                "Search the complete catalog of tools from every configured MCP server. "
                "Use this when the current exposed tool list does not include a capability you need, "
                "when a tool is unfamiliar, or when a new/unclassified provider may be relevant. "
                "Every discovered tool is eligible regardless of category or explicit capability mapping. "
                "Returns each tool's exact exposed name, provider identity, description and input schema; "
                "duplicate original names are provider-qualified. "
                "This operation only discovers tools; it does not execute candidates."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "intent": {"type": "string", "description": "Natural-language description of the task/capability to find."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 30, "default": 10},
                    "provider": {"type": "string", "description": "Optional server-name filter."},
                },
                "required": ["intent"],
            },
        }

    def discover(self, intent: str, limit: int = 10, provider: str = "", include_unclassified: bool = True) -> dict[str, Any]:
        # Materialize the current export route table first so candidate
        # exposed_name values are always valid, even for direct API discovery
        # before a client has requested tools/list in this process.
        self.exported_tools()
        query = _expand_discovery_tokens(_tokens(intent))
        if not query:
            raise ValueError("intent must contain at least one searchable word")
        limit = max(1, min(int(limit), 30))
        provider_filter = str(provider or "").casefold()
        items = self.inventory(include_schemas=True)["tools"]
        with self._lock:
            reverse_exports = {value["route_id"]: alias for alias, value in self._last_export.items()}
        scored = []
        for item in items:
            if provider_filter and provider_filter not in item["server"].casefold():
                continue
            schema_text = ""
            schema = item.get("inputSchema")
            if isinstance(schema, dict):
                schema_parts = [str(schema.get("description", ""))]
            for property_name, property_schema in (schema.get("properties") or {}).items():
                schema_parts.append(str(property_name))
                if isinstance(property_schema, dict):
                    schema_parts.append(str(property_schema.get("description", "")))
                    schema_parts.extend(str(value) for value in property_schema.get("enum", []) if isinstance(value, (str, int, float)))
            schema_text = " ".join(schema_parts)
            name_tokens = _tokens(item["tool"].replace("_", " "))
            desc_tokens = _tokens(item["description"])
            schema_tokens = _tokens(schema_text)
            name_hits = len(query & name_tokens)
            desc_hits = len(query & desc_tokens)
            schema_hits = len(query & schema_tokens)
            capability_hits = sum(1 for cap in item["capabilities"] if cap["enabled"] and _tokens(cap["name"]) & query)
            # Explicit mappings influence ranking only; unmapped tools remain eligible.
            score = name_hits * 18 + desc_hits * 4 + schema_hits * 2 + capability_hits * 8 + max(0, item["mapped_priority"]) // 25
            coverage = min(1.0, (name_hits * 2 + desc_hits + schema_hits * 0.5) / max(1, len(query) * 2))
            if score > 0:
                scored.append({
                    "server": item["server"], "tool": item["tool"], "exposed_name": reverse_exports.get(item["route_id"], item["tool"]), "route_id": item["route_id"],
                    "description": item["description"], "inputSchema": item["inputSchema"],
                    "outputSchema": copy.deepcopy(item["outputSchema"]) if isinstance(item.get("outputSchema"), dict) else None,
                    "classification": item["classification"], "capabilities": item["capabilities"],
                    "score": score, "coverage": round(coverage, 3),
                    "match_reason": "name/description/schema match" if name_hits or desc_hits or schema_hits else "capability mapping match",
                })
        scored.sort(key=lambda item: (-item["score"], -item["coverage"], item["server"].casefold(), item["tool"].casefold()))
        return {
            "api_version": self.API_VERSION,
            "intent": intent,
            "include_unclassified": True,
            "catalog_tool_count": len(items),
            "candidate_count": len(scored),
            "candidates": scored[:limit],
            "note": "Discovery only. Select a candidate and invoke its exact tool name separately.",
        }

    def resolve_exported_name(self, exposed_name: str) -> dict[str, str] | None:
        with self._lock:
            route = self._last_export.get(str(exposed_name))
        if route:
            return dict(route)
        # Backward-compatible lookup for unique original names.
        matches = []
        for conn in self._connections():
            for tool in conn.get("tools", []) if isinstance(conn.get("tools"), list) else []:
                if isinstance(tool, dict) and tool.get("name") == exposed_name:
                    matches.append({"server": str(conn.get("name", "")), "tool": str(exposed_name), "route_id": self._route_id(str(conn.get("name", "")), str(exposed_name))})
        return matches[0] if matches else None

    def call_exported(self, exposed_name: str, arguments: dict[str, Any]) -> Any:
        if not isinstance(arguments, dict):
            raise ValueError("MCP tool arguments must be an object")
        route = self.resolve_exported_name(exposed_name)
        if route is None:
            raise MCPCapabilityError(f"Unknown MCP tool {exposed_name!r}", code="tool_not_found", details={"tool": exposed_name})
        return self._tool_caller(route["server"], route["tool"], arguments)

    def invoke_capability(self, capability: str, arguments: dict[str, Any], route_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            routes = copy.deepcopy(self._mappings.get(str(capability), []))
        resolved = []
        inventory = {item["route_id"]: item for item in self.inventory(include_schemas=True)["tools"]}
        for route in routes:
            if not route["enabled"]:
                continue
            target = inventory.get(route["route_id"])
            resolved.append((route, target))
        available = [(route, target) for route, target in resolved if target is not None]
        if route_id:
            selected_pair = next(((route, target) for route, target in available if route["route_id"] == route_id), None)
            if selected_pair is None:
                raise MCPCapabilityError("Requested route is not configured and available", code="route_unavailable", details={"capability": capability, "route_id": route_id})
        else:
            selected_pair = available[0] if available else None
        if selected_pair is None:
            raise MCPCapabilityError(f"No configured route is available for capability {capability!r}", code="capability_unavailable", details={"capability": capability})
        route, target = selected_pair
        provider_arguments = copy.deepcopy(route["argument_defaults"])
        for key, value in arguments.items():
            provider_arguments[route["argument_map"].get(key, key)] = value
        result = self._tool_caller(route["server"], route["tool"], provider_arguments)
        return {"capability": capability, "server": route["server"], "tool": route["tool"], "route_id": route["route_id"], "result": result}

    def describe(self) -> dict[str, Any]:
        inventory = self.inventory(include_schemas=True)
        with self._lock:
            mappings = copy.deepcopy(self._mappings)
        output_mappings = {}
        by_route = {item["route_id"]: item for item in inventory["tools"]}
        for capability, routes in mappings.items():
            output_mappings[capability] = []
            for route in routes:
                target = by_route.get(route["route_id"])
                output_mappings[capability].append({
                    "server": route["server"], "tool": route["tool"], "route_id": route["route_id"], "mapping_id": route["mapping_id"],
                    "priority": route["priority"], "enabled": route["enabled"],
                    "status": "available" if target else "unavailable",
                    "inputSchema": target.get("inputSchema") if target else None,
                })
        return {**inventory, "capability_mappings": output_mappings}

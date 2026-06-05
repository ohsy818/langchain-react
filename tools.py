import json
from contextvars import ContextVar

import httpx
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient

_current_tenant_id: ContextVar[str] = ContextVar("current_tenant_id", default="")

_MEMENTO_BASE_URL = "http://localhost:8005"
_MAX_CHARS_PER_CHUNK = 600


def _format_docs(docs: list) -> str:
    if not docs:
        return "No relevant documents found."

    lines: list[str] = []
    for i, doc in enumerate(docs, 1):
        meta    = doc.get("metadata") or {}
        content = (doc.get("page_content") or "").strip()
        if len(content) > _MAX_CHARS_PER_CHUNK:
            content = content[:_MAX_CHARS_PER_CHUNK] + "…"

        source      = meta.get("file_name") or meta.get("source") or "unknown"
        chunk_idx   = meta.get("chunk_index", "?")
        source_type = meta.get("source_type", "")
        scope       = meta.get("knowledge_scope", "")
        folder      = meta.get("drive_folder_name", "")

        tags: list[str] = []
        if source_type == "glossary":
            tags.append("📖glossary")
        elif scope == "global":
            tags.append("🌐global")
        elif scope == "room":
            tags.append("🏠room")
        if folder:
            tags.append(f"📂{folder}")

        tag_str = f"  [{', '.join(tags)}]" if tags else ""
        header  = f"[{i}] {source}#{chunk_idx}{tag_str}"
        lines.append(f"{header}\n{content}")

    return "\n\n---\n\n".join(lines)


@tool("memento-retrieve")
async def memento_retrieve(
    query: str,
    top_k: int = 5,
    room_id: str | None = None,
    file_ids: list[str] | None = None,
    drive_folder_id: str | None = None,
    proc_inst_id: str | None = None,
    all_docs: bool = False,
) -> str:
    """Search internal company documents via vector-embedding retrieval.

    Returns the most semantically relevant document chunks for the given query.
    Use the narrowing parameters to focus the search scope:

    Scope priority (highest → lowest):
      1. file_ids      — search only the specified files
      2. room_id       — search a specific room's documents (+ global knowledge)
      3. proc_inst_id  — search documents tied to a process instance
      4. all_docs      — search across ALL tenant documents
      5. (default)     — search process-output documents only

    drive_folder_id can be combined with any scope to further restrict to a
    specific Google Drive folder.

    Args:
        query:          Natural-language search query.
        top_k:          Number of chunks to return (1–50). Default 5.
        room_id:        Restrict search to a specific room (optional).
        file_ids:       Restrict search to specific file IDs (optional).
        drive_folder_id: Restrict search to a Google Drive folder (optional).
        proc_inst_id:   Restrict search to a specific process instance (optional).
        all_docs:       If True, search all tenant documents regardless of type.
    """
    tenant_id = _current_tenant_id.get()
    params: dict = {
        "query": query,
        "tenant_id": tenant_id,
        "top_k": min(max(top_k, 1), 50),
    }
    if room_id:
        params["room_id"] = room_id
    if file_ids:
        params["file_ids"] = file_ids
    if drive_folder_id:
        params["drive_folder_id"] = drive_folder_id
    if proc_inst_id:
        params["proc_inst_id"] = proc_inst_id
    if all_docs:
        params["all_docs"] = "true"

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(f"{_MEMENTO_BASE_URL}/retrieve", params=params)
            resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        return f"ERROR {e.response.status_code}: {e.response.text[:300]}"
    except httpx.RequestError as e:
        return f"ERROR (network): {e}"

    try:
        docs = resp.json().get("response") or []
    except Exception:
        return f"ERROR: invalid JSON — {resp.text[:200]}"

    return _format_docs(docs)


@tool("memento-search")
async def memento_search(
    query: str,
    top_k: int = 5,
    file_ids: list[str] | None = None,
    exclude_chunk_ids: list[str] | None = None,
) -> str:
    """Strict vector search over internal company documents. No implicit magic.

    Unlike memento-retrieve, this performs a single pure vector search with no
    hidden behaviors (no small-doc expansion, no glossary merge, no room/proc_inst
    branching). Always returns exactly top_k chunks across all matched files.

    Use this when you need precise, predictable retrieval — for example, when
    searching specific files or excluding already-seen chunks.

    Args:
        query:             Natural-language search query.
        top_k:             Number of chunks to return (1–50). Default 5.
        file_ids:          Restrict search to specific file IDs (optional).
                           If omitted, searches across the entire tenant.
        exclude_chunk_ids: Chunk IDs to exclude from results (optional).
    """
    tenant_id = _current_tenant_id.get()
    params: dict = {
        "query": query,
        "tenant_id": tenant_id,
        "top_k": min(max(top_k, 1), 50),
    }
    if file_ids:
        params["file_ids"] = file_ids
    if exclude_chunk_ids:
        params["exclude_chunk_ids"] = exclude_chunk_ids

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(f"{_MEMENTO_BASE_URL}/search", params=params)
            resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        return f"ERROR {e.response.status_code}: {e.response.text[:300]}"
    except httpx.RequestError as e:
        return f"ERROR (network): {e}"

    try:
        docs = resp.json().get("response") or []
    except Exception:
        return f"ERROR: invalid JSON — {resp.text[:200]}"

    return _format_docs(docs)


def _read_mcp_config(config_path: str = "mcp.json") -> dict:
    try:
        with open(config_path) as f:
            raw = json.load(f)
        servers = {}
        for name, cfg in raw.get("mcpServers", {}).items():
            servers[name] = {"url": cfg["url"], "transport": "streamable_http"}
        return servers
    except FileNotFoundError:
        return {}


async def load_mcp_tools(config_path: str = "mcp.json") -> list:
    servers = _read_mcp_config(config_path)
    if not servers:
        return []
    client = MultiServerMCPClient(servers)
    return await client.get_tools()

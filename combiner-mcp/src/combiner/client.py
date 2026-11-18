"""Reusable stdio MCP client for callers in the DecompRoute orchestration layer.

Install ``combiner-mcp`` into the caller's Python environment with
``python -m pip install -e ./combiner-mcp``. The client launches the Combiner
server as a child process using the same interpreter, so no edits to the Router
or Executor packages are required.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping


COMBINER_PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMBINER_SRC = COMBINER_PROJECT_ROOT / "src"


def _server_parameters(env: Mapping[str, str] | None = None):
    # Import lazily: importing adapters should not require an active MCP client.
    from mcp import StdioServerParameters

    # Pass only the environment the local server needs; do not copy unrelated
    # shell credentials into a child process by default.
    pass_through = (
        "PATH", "HOME", "USER", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL",
        "COMBINER_MODEL", "OLLAMA_HOST", "OLLAMA_API_KEY",
    )
    child_env = {
        key: os.environ[key]
        for key in pass_through
        if key in os.environ and isinstance(os.environ[key], str)
    }
    if env:
        child_env.update({str(key): str(value) for key, value in env.items()})

    existing_pythonpath = child_env.get("PYTHONPATH", "")
    pythonpath_parts = [str(COMBINER_SRC)]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    child_env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "combiner.server"],
        env=child_env,
    )


def _extract_structured_result(result: Any) -> dict[str, Any]:
    if getattr(result, "isError", False) or getattr(result, "is_error", False):
        messages = [
            getattr(block, "text", "")
            for block in (getattr(result, "content", None) or [])
        ]
        raise RuntimeError("Combiner MCP tool failed: " + "\n".join(x for x in messages if x))

    structured = getattr(result, "structuredContent", None)
    if structured is None:
        structured = getattr(result, "structured_content", None)
    if isinstance(structured, Mapping):
        return dict(structured)

    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(decoded, dict):
                return decoded

    raise RuntimeError("Combiner MCP returned no structured JSON result.")


async def _call_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    async with stdio_client(_server_parameters(env)) as (read, write):
        async with ClientSession(
            read,
            write,
            read_timeout_seconds=300.0,
        ) as session:
            await session.initialize()
            tools = await session.list_tools()
            available = {tool.name for tool in tools.tools}
            if tool_name not in available:
                raise RuntimeError(
                    f"Combiner server does not expose {tool_name!r}. "
                    f"Available tools: {sorted(available)}"
                )
            result = await session.call_tool(tool_name, arguments=arguments)
            return _extract_structured_result(result)


def _json_compatible_decomposition(decomposition: Any) -> Any:
    if hasattr(decomposition, "plan") and not hasattr(decomposition, "subtasks"):
        decomposition = decomposition.plan
    if hasattr(decomposition, "model_dump"):
        return decomposition.model_dump(mode="json")
    return decomposition


async def call_combiner_subtask_outputs(
    user_question: str,
    subtask_outputs: list[dict[str, Any]],
    *,
    workflow_metadata: dict[str, Any] | None = None,
    output_type: str | None = None,
    result_schema: dict[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Call the Combiner with normalized outputs and an optional result type."""

    arguments: dict[str, Any] = {
        "user_question": user_question,
        "subtask_outputs": subtask_outputs,
    }

    if workflow_metadata is not None:
        arguments["workflow_metadata"] = workflow_metadata

    if output_type is not None:
        arguments["output_type"] = output_type

    if result_schema is not None:
        arguments["result_schema"] = result_schema

    return await _call_tool(
        "combine_subtask_outputs",
        arguments,
        env=env,
    )


async def call_combiner_executor_workflow(
    decomposition: Any,
    workflow_result: Mapping[str, Any],
    *,
    allow_partial: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Adapt and combine a real Executor workflow through the MCP protocol.

    Intended to be called after ``execute_workflow`` returns. It starts the
    local Combiner MCP server over stdio, invokes ``combine_executor_workflow``,
    and returns the structured result.
    """
    arguments = {
        "decomposition": _json_compatible_decomposition(decomposition),
        "workflow_result": dict(workflow_result),
        "allow_partial": allow_partial,
    }
    return await _call_tool("combine_executor_workflow", arguments, env=env)

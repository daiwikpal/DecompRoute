"""Test-only fallbacks for integrations absent from minimal CI containers."""

import sys
import types

try:
    import ollama  # noqa: F401
except ModuleNotFoundError:
    ollama_stub = types.ModuleType("ollama")

    def _missing_chat(**kwargs):
        raise RuntimeError("Ollama client is not installed in this test environment.")

    ollama_stub.chat = _missing_chat
    sys.modules["ollama"] = ollama_stub

try:
    import mcp.server  # noqa: F401
except ModuleNotFoundError:
    # The production dependency is declared in pyproject.toml. This minimal
    # registration stub lets CI verify the declared tool surface without having
    # to install or launch the external MCP runtime.
    mcp_stub = types.ModuleType("mcp")
    mcp_stub.__path__ = []
    server_stub = types.ModuleType("mcp.server")

    class MCPServerStub:
        def __init__(self, name):
            self.name = name
            self.registered_tools = {}

        def tool(self):
            def decorator(function):
                self.registered_tools[function.__name__] = function
                return function
            return decorator

        def run(self, *args, **kwargs):
            raise RuntimeError("The MCP runtime is not installed in this test container.")

    server_stub.MCPServer = MCPServerStub
    mcp_stub.server = server_stub
    sys.modules["mcp"] = mcp_stub
    sys.modules["mcp.server"] = server_stub

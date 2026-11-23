from mcp.server import MCPServer

mcp = MCPServer("Combiner Smoke Test")


@mcp.tool()
def ping() -> str:
    """Check whether the MCP server responds."""
    return "pong"


if __name__ == "__main__":
    mcp.run()

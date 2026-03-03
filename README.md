# langchain-marcopolo

LangChain Deep Agents sandbox integration for Marcopolo MCP server.

## Installation

```bash
pip install langchain-marcopolo
```

## Usage

```python
from langchain_marcopolo import MarcopoloSandbox

sandbox = MarcopoloSandbox(
    server_url="https://marcopolo.example.com/mcp",
    token="your-bearer-token",
)

# Execute commands
result = sandbox.execute("echo hello")
print(result.output)  # "hello"

# All BaseSandbox operations work automatically:
# sandbox.read(), sandbox.write(), sandbox.edit(),
# sandbox.grep_raw(), sandbox.glob_info(), sandbox.ls_info()

# File transfer
sandbox.upload_files([("/workspace/data.txt", b"file content")])
responses = sandbox.download_files(["/workspace/data.txt"])

# Cleanup
sandbox.close()
```

### Context Manager

```python
with MarcopoloSandbox(server_url=url, token=token) as sandbox:
    result = sandbox.execute("ls /workspace")
```

## Development

```bash
pip install -e ".[dev]"
make test          # Unit tests
make lint          # Ruff + mypy
make integration_tests  # Requires MARCOPOLO_SERVER_URL and MARCOPOLO_TOKEN
```

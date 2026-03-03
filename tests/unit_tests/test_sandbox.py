"""Unit tests for MarcopoloSandbox using mocked MCP sessions."""

from __future__ import annotations

import base64
import json
from unittest.mock import AsyncMock, MagicMock

from deepagents.backends.protocol import ExecuteResponse
from mcp.types import CallToolResult, TextContent

from langchain_marcopolo.sandbox import MarcopoloSandbox

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tool_result(data: dict, *, is_error: bool = False) -> CallToolResult:
    """Build a CallToolResult with a JSON TextContent payload."""
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(data))],
        isError=is_error,
    )


def _success_result(stdout: str, exit_code: int = 0, stderr: str = "") -> CallToolResult:
    return _make_tool_result(
        {
            "success": exit_code == 0,
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "execution_time": 0.1,
        }
    )


# ---------------------------------------------------------------------------
# _parse_tool_result
# ---------------------------------------------------------------------------


class TestParseToolResult:
    """Tests for the static _parse_tool_result method."""

    def test_success_stdout_only(self):
        result = _success_result("hello world")
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.output == "hello world"
        assert resp.exit_code == 0

    def test_success_with_stderr(self):
        result = _success_result("output", stderr="warning: something")
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert "output" in resp.output
        assert "warning: something" in resp.output
        assert resp.exit_code == 0

    def test_nonzero_exit_code(self):
        result = _success_result("", exit_code=42, stderr="command not found")
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.exit_code == 42
        assert "command not found" in resp.output

    def test_exit_code_1_string_not_found(self):
        """BaseSandbox.edit() relies on exit code 1 meaning 'string not found'."""
        result = _success_result("", exit_code=1)
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.exit_code == 1

    def test_exit_code_2_multiple_occurrences(self):
        """BaseSandbox.edit() relies on exit code 2 meaning 'multiple occurrences'."""
        result = _success_result("", exit_code=2)
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.exit_code == 2

    def test_exit_code_3_file_not_found(self):
        """BaseSandbox.edit() relies on exit code 3 for file-not-found."""
        result = _success_result("", exit_code=3)
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.exit_code == 3

    def test_timeout_response(self):
        result = _make_tool_result(
            {
                "success": False,
                "error": "Command timeout",
                "message": "Command exceeded timeout of 300s",
                "execution_time": 300.0,
                "next_actions": ["Try with a longer timeout"],
            }
        )
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.exit_code == 1
        assert "timeout" in resp.output.lower()

    def test_execution_failure_response(self):
        result = _make_tool_result(
            {
                "success": False,
                "error": "Execution failed",
                "message": "Pod not found",
                "execution_time": 0.0,
                "next_actions": [],
            }
        )
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.exit_code == 1
        assert "Pod not found" in resp.output

    def test_mcp_level_error(self):
        result = CallToolResult(
            content=[TextContent(type="text", text="Authentication failed")],
            isError=True,
        )
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.exit_code == 1
        assert "Authentication failed" in resp.output

    def test_mcp_error_empty_content(self):
        result = CallToolResult(content=[], isError=True)
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.exit_code == 1
        assert resp.output == "MCP error"

    def test_empty_text_content(self):
        result = CallToolResult(
            content=[TextContent(type="text", text="")],
            isError=False,
        )
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.output == ""
        assert resp.exit_code == 0

    def test_non_json_text(self):
        result = CallToolResult(
            content=[TextContent(type="text", text="not json at all")],
            isError=False,
        )
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.output == "not json at all"
        assert resp.exit_code == 0

    def test_empty_stdout_and_stderr(self):
        result = _success_result("", exit_code=0, stderr="")
        resp = MarcopoloSandbox._parse_tool_result(result)
        assert resp.output == ""
        assert resp.exit_code == 0


# ---------------------------------------------------------------------------
# id property
# ---------------------------------------------------------------------------


class TestIdProperty:
    def test_id_format(self):
        sandbox = MarcopoloSandbox(
            server_url="https://example.com/mcp",
            token="test-token",
        )
        assert sandbox.id.startswith("marcopolo-")
        assert len(sandbox.id) == len("marcopolo-") + 12

    def test_id_deterministic(self):
        s1 = MarcopoloSandbox(server_url="https://a.com/mcp", token="tok1")
        s2 = MarcopoloSandbox(server_url="https://a.com/mcp", token="tok1")
        assert s1.id == s2.id

    def test_id_differs_by_url(self):
        s1 = MarcopoloSandbox(server_url="https://a.com/mcp", token="tok")
        s2 = MarcopoloSandbox(server_url="https://b.com/mcp", token="tok")
        assert s1.id != s2.id

    def test_id_differs_by_token(self):
        s1 = MarcopoloSandbox(server_url="https://a.com/mcp", token="tok1")
        s2 = MarcopoloSandbox(server_url="https://a.com/mcp", token="tok2")
        assert s1.id != s2.id


# ---------------------------------------------------------------------------
# execute (mocked session)
# ---------------------------------------------------------------------------


class TestExecute:
    """Test execute() with a mocked MCP session."""

    def _make_sandbox(self) -> MarcopoloSandbox:
        sandbox = MarcopoloSandbox(
            server_url="https://example.com/mcp",
            token="test-token",
        )
        return sandbox

    def test_execute_simple(self):
        sandbox = self._make_sandbox()
        mock_session = AsyncMock()
        mock_session.call_tool.return_value = _success_result("hello\n")

        # Patch _ensure_session to return our mock
        sandbox._ensure_session = AsyncMock(return_value=mock_session)

        result = sandbox.execute("echo hello")

        assert isinstance(result, ExecuteResponse)
        assert result.output == "hello\n"
        assert result.exit_code == 0
        mock_session.call_tool.assert_called_once_with(
            "execute_command",
            {"command": "echo hello", "timeout": 300},
        )
        sandbox.close()

    def test_execute_nonzero_exit(self):
        sandbox = self._make_sandbox()
        mock_session = AsyncMock()
        mock_session.call_tool.return_value = _success_result("", exit_code=1, stderr="not found")

        sandbox._ensure_session = AsyncMock(return_value=mock_session)

        result = sandbox.execute("false")
        assert result.exit_code == 1
        assert "not found" in result.output
        sandbox.close()

    def test_execute_preserves_edit_exit_codes(self):
        """Critical: edit() relies on exit codes 0-3."""
        sandbox = self._make_sandbox()
        mock_session = AsyncMock()
        sandbox._ensure_session = AsyncMock(return_value=mock_session)

        for code in [0, 1, 2, 3]:
            mock_session.call_tool.return_value = _success_result(
                str(code) if code == 0 else "", exit_code=code
            )
            result = sandbox.execute(f"exit {code}")
            assert result.exit_code == code, f"Expected exit code {code}, got {result.exit_code}"

        sandbox.close()


# ---------------------------------------------------------------------------
# upload_files / download_files (mocked execute)
# ---------------------------------------------------------------------------


class TestUploadFiles:
    def test_upload_small_file(self):
        sandbox = MarcopoloSandbox(server_url="https://x.com/mcp", token="t")
        sandbox.execute = MagicMock(return_value=ExecuteResponse(output="", exit_code=0))

        responses = sandbox.upload_files([("/workspace/test.txt", b"hello")])
        assert len(responses) == 1
        assert responses[0].path == "/workspace/test.txt"
        assert responses[0].error is None

        # Verify base64 encoding was used in the command
        cmd = sandbox.execute.call_args[0][0]
        b64 = base64.b64encode(b"hello").decode()
        assert b64 in cmd

    def test_upload_failure(self):
        sandbox = MarcopoloSandbox(server_url="https://x.com/mcp", token="t")
        sandbox.execute = MagicMock(
            return_value=ExecuteResponse(output="Permission denied", exit_code=1)
        )

        responses = sandbox.upload_files([("/readonly/test.txt", b"data")])
        assert len(responses) == 1
        assert responses[0].error == "permission_denied"

    def test_upload_multiple_files(self):
        sandbox = MarcopoloSandbox(server_url="https://x.com/mcp", token="t")
        sandbox.execute = MagicMock(return_value=ExecuteResponse(output="", exit_code=0))

        files = [
            ("/workspace/a.txt", b"aaa"),
            ("/workspace/b.txt", b"bbb"),
        ]
        responses = sandbox.upload_files(files)
        assert len(responses) == 2
        assert all(r.error is None for r in responses)
        assert sandbox.execute.call_count == 2

    def test_upload_large_file_uses_heredoc(self):
        sandbox = MarcopoloSandbox(server_url="https://x.com/mcp", token="t")
        sandbox.execute = MagicMock(return_value=ExecuteResponse(output="", exit_code=0))

        # Create content that produces > 100KB of base64
        content = b"x" * 100_000
        sandbox.upload_files([("/workspace/big.bin", content)])

        cmd = sandbox.execute.call_args[0][0]
        assert "B64EOF" in cmd


class TestDownloadFiles:
    def test_download_success(self):
        sandbox = MarcopoloSandbox(server_url="https://x.com/mcp", token="t")
        content = b"file content here"
        b64_output = base64.b64encode(content).decode()
        sandbox.execute = MagicMock(return_value=ExecuteResponse(output=b64_output, exit_code=0))

        responses = sandbox.download_files(["/workspace/test.txt"])
        assert len(responses) == 1
        assert responses[0].content == content
        assert responses[0].error is None

    def test_download_file_not_found(self):
        sandbox = MarcopoloSandbox(server_url="https://x.com/mcp", token="t")
        sandbox.execute = MagicMock(
            return_value=ExecuteResponse(
                output="base64: /nope.txt: No such file or directory", exit_code=1
            )
        )

        responses = sandbox.download_files(["/nope.txt"])
        assert responses[0].error == "file_not_found"

    def test_download_is_directory(self):
        sandbox = MarcopoloSandbox(server_url="https://x.com/mcp", token="t")
        sandbox.execute = MagicMock(
            return_value=ExecuteResponse(output="base64: /workspace: Is a directory", exit_code=1)
        )

        responses = sandbox.download_files(["/workspace"])
        assert responses[0].error == "is_directory"

    def test_download_permission_denied(self):
        sandbox = MarcopoloSandbox(server_url="https://x.com/mcp", token="t")
        sandbox.execute = MagicMock(
            return_value=ExecuteResponse(
                output="base64: /root/secret: Permission denied", exit_code=1
            )
        )

        responses = sandbox.download_files(["/root/secret"])
        assert responses[0].error == "permission_denied"

    def test_download_multiple(self):
        sandbox = MarcopoloSandbox(server_url="https://x.com/mcp", token="t")

        results = [
            ExecuteResponse(output=base64.b64encode(b"aaa").decode(), exit_code=0),
            ExecuteResponse(output="No such file", exit_code=1),
        ]
        sandbox.execute = MagicMock(side_effect=results)

        responses = sandbox.download_files(["/workspace/a.txt", "/nope.txt"])
        assert responses[0].content == b"aaa"
        assert responses[0].error is None
        assert responses[1].error == "file_not_found"


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_context_manager(self):
        with MarcopoloSandbox(server_url="https://x.com/mcp", token="t") as sandbox:
            assert sandbox.id.startswith("marcopolo-")
        # After exit, loop should be cleaned up (or never started)
        assert sandbox._loop is None or not sandbox._loop.is_running()

    def test_default_timeout_clamped(self):
        sandbox = MarcopoloSandbox(server_url="https://x.com/mcp", token="t", default_timeout=9999)
        assert sandbox._default_timeout == 300

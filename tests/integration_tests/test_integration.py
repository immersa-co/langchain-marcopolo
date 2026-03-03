"""Integration tests for MarcopoloSandbox against a live server.

Requires environment variables:
    MARCOPOLO_SERVER_URL — e.g. https://marcopolo.example.com/mcp
    MARCOPOLO_TOKEN      — valid bearer token
"""

from __future__ import annotations

import os
import uuid

import pytest

from langchain_marcopolo.sandbox import MarcopoloSandbox

_SERVER_URL = os.environ.get("MARCOPOLO_SERVER_URL", "")
_TOKEN = os.environ.get("MARCOPOLO_TOKEN", "")

pytestmark = pytest.mark.integration

requires_server = pytest.mark.skipif(
    not (_SERVER_URL and _TOKEN),
    reason="MARCOPOLO_SERVER_URL and MARCOPOLO_TOKEN must be set",
)


@pytest.fixture
def sandbox():
    sb = MarcopoloSandbox(server_url=_SERVER_URL, token=_TOKEN)
    yield sb
    sb.close()


@requires_server
class TestExecuteIntegration:
    def test_echo(self, sandbox: MarcopoloSandbox):
        result = sandbox.execute("echo hello")
        assert result.exit_code == 0
        assert "hello" in result.output

    def test_exit_code(self, sandbox: MarcopoloSandbox):
        result = sandbox.execute("exit 42")
        assert result.exit_code == 42

    def test_stderr(self, sandbox: MarcopoloSandbox):
        result = sandbox.execute("echo err >&2")
        assert "err" in result.output

    def test_multiline_output(self, sandbox: MarcopoloSandbox):
        result = sandbox.execute("echo line1 && echo line2 && echo line3")
        assert result.exit_code == 0
        lines = result.output.strip().split("\n")
        assert len(lines) >= 3


@requires_server
class TestFileOperationsIntegration:
    def test_write_and_read_file(self, sandbox: MarcopoloSandbox):
        filename = f"/workspace/test_{uuid.uuid4().hex[:8]}.txt"
        content = "hello from integration test"

        # Write
        sandbox.execute(f"echo '{content}' > {filename}")

        # Read back
        result = sandbox.execute(f"cat {filename}")
        assert result.exit_code == 0
        assert content in result.output

        # Cleanup
        sandbox.execute(f"rm -f {filename}")

    def test_upload_and_download(self, sandbox: MarcopoloSandbox):
        filename = f"/workspace/upload_{uuid.uuid4().hex[:8]}.bin"
        original = b"binary\x00content\xff\xfe"

        # Upload
        upload_resp = sandbox.upload_files([(filename, original)])
        assert len(upload_resp) == 1
        assert upload_resp[0].error is None

        # Download
        download_resp = sandbox.download_files([filename])
        assert len(download_resp) == 1
        assert download_resp[0].error is None
        assert download_resp[0].content == original

        # Cleanup
        sandbox.execute(f"rm -f {filename}")

    def test_download_nonexistent(self, sandbox: MarcopoloSandbox):
        resp = sandbox.download_files(["/workspace/does_not_exist_12345.txt"])
        assert resp[0].error is not None


@requires_server
class TestBaseSandboxMethodsIntegration:
    """Verify inherited BaseSandbox methods work end-to-end."""

    def test_ls_info(self, sandbox: MarcopoloSandbox):
        entries = sandbox.ls_info("/workspace")
        assert isinstance(entries, list)

    def test_write_read_edit(self, sandbox: MarcopoloSandbox):
        filename = f"/workspace/edit_test_{uuid.uuid4().hex[:8]}.txt"

        # Use BaseSandbox.write (creates new file)
        write_result = sandbox.write(filename, "alpha beta gamma")
        assert write_result.error is None

        # Use BaseSandbox.read
        content = sandbox.read(filename)
        assert "alpha beta gamma" in content

        # Use BaseSandbox.edit
        edit_result = sandbox.edit(filename, "beta", "BETA")
        assert edit_result.error is None
        assert edit_result.occurrences == 1

        # Verify edit applied
        content = sandbox.read(filename)
        assert "alpha BETA gamma" in content

        # Cleanup
        sandbox.execute(f"rm -f {filename}")

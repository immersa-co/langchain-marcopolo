"""Marcopolo MCP sandbox backend for LangChain Deep Agents.

Implements BaseSandbox by routing execute() calls through Marcopolo's
execute_command MCP tool via the official `mcp` Python SDK.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import hashlib
import json
import logging
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileOperationError,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.types import CallToolResult, TextContent

_T = TypeVar("_T")
logger = logging.getLogger(__name__)


class MarcopoloSandbox(BaseSandbox):
    """Sandbox backend that executes commands via Marcopolo's MCP server.

    Uses the ``mcp`` SDK's ``ClientSession`` + ``streamablehttp_client`` to
    call the ``execute_command`` tool on a remote Marcopolo server. Since the
    MCP SDK is async-only while ``BaseSandbox.execute()`` is sync, a dedicated
    background asyncio event loop bridges the gap.

    Args:
        server_url: Marcopolo MCP server URL (e.g. ``https://host/mcp``).
        token: Pre-generated bearer token for authentication.
        default_timeout: Default command timeout in seconds (max 300).
    """

    def __init__(
        self,
        *,
        server_url: str,
        token: str,
        default_timeout: int = 300,
    ) -> None:
        self._server_url = server_url
        self._token = token
        self._default_timeout = min(default_timeout, 300)

        # Background event loop (lazily started)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None

        # MCP session (lazily created on the background loop)
        self._session: ClientSession | None = None
        self._session_lock: asyncio.Lock | None = None  # created on background loop
        self._cleanup_funcs: list[Any] = []  # read/write streams + cleanup from context managers

        # Stable id derived from server_url + token
        url_token_hash = hashlib.sha256(f"{self._server_url}:{self._token}".encode()).hexdigest()[
            :12
        ]
        self._id = f"marcopolo-{url_token_hash}"

    # ------------------------------------------------------------------
    # Async infrastructure
    # ------------------------------------------------------------------

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        """Lazily start a daemon thread running an asyncio event loop."""
        if self._loop is not None and self._loop.is_running():
            return self._loop

        loop = asyncio.new_event_loop()
        self._session_lock = asyncio.Lock()

        def _run(lp: asyncio.AbstractEventLoop) -> None:
            asyncio.set_event_loop(lp)
            lp.run_forever()

        thread = threading.Thread(target=_run, args=(loop,), daemon=True)
        thread.start()
        self._loop = loop
        self._loop_thread = thread
        return loop

    def _run_async(self, coro: Coroutine[Any, Any, _T]) -> _T:
        """Submit *coro* to the background loop and block for its result."""
        loop = self._ensure_loop()
        future: concurrent.futures.Future[_T] = asyncio.run_coroutine_threadsafe(coro, loop)
        return future.result()

    async def _ensure_session(self) -> ClientSession:
        """Lazily create the MCP ClientSession (called on the background loop)."""
        assert self._session_lock is not None
        async with self._session_lock:
            if self._session is not None:
                return self._session

            headers = {"Authorization": f"Bearer {self._token}"}

            # streamablehttp_client returns an async context-manager yielding
            # (read_stream, write_stream, _get_session_id).
            ctx = streamablehttp_client(self._server_url, headers=headers)
            streams = await ctx.__aenter__()
            self._cleanup_funcs.append(ctx)  # so we can __aexit__ later

            read_stream, write_stream = streams[0], streams[1]

            session_ctx = ClientSession(read_stream, write_stream)
            session = await session_ctx.__aenter__()
            self._cleanup_funcs.append(session_ctx)

            await session.initialize()
            self._session = session
            return session

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_tool_result(result: CallToolResult) -> ExecuteResponse:
        """Convert an MCP ``CallToolResult`` into an ``ExecuteResponse``.

        Marcopolo's ``execute_command`` returns a JSON dict as the single
        ``TextContent`` item::

            {"success": bool, "exit_code": int, "stdout": str, "stderr": str,
             "execution_time": float}

        On MCP-level errors the ``isError`` flag is set.
        """
        # MCP-level error (auth failure, tool not found, etc.)
        if result.isError:
            text = ""
            for item in result.content:
                if isinstance(item, TextContent):
                    text += item.text
            return ExecuteResponse(output=text or "MCP error", exit_code=1)

        # Extract the JSON payload from the first TextContent
        text = ""
        for item in result.content:
            if isinstance(item, TextContent):
                text = item.text
                break

        if not text:
            return ExecuteResponse(output="", exit_code=0)

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Non-JSON response — return raw text
            return ExecuteResponse(output=text, exit_code=0)

        # Timeout / execution-failure responses have "error" key instead of "stdout"
        if "error" in data and "stdout" not in data:
            message = data.get("message", data.get("error", "Unknown error"))
            return ExecuteResponse(output=message, exit_code=1)

        stdout = data.get("stdout", "")
        stderr = data.get("stderr", "")
        exit_code = data.get("exit_code", 0)

        # Combine stdout + stderr (matching Modal/Runloop pattern)
        parts = []
        if stdout:
            parts.append(stdout)
        if stderr:
            parts.append(stderr)
        output = "\n".join(parts) if parts else ""

        return ExecuteResponse(output=output, exit_code=exit_code)

    # ------------------------------------------------------------------
    # BaseSandbox required methods
    # ------------------------------------------------------------------

    @property
    def id(self) -> str:
        return self._id

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Execute a shell command on the Marcopolo server."""
        effective_timeout = timeout if timeout is not None else self._default_timeout
        return self._run_async(self._aexecute(command, effective_timeout))

    async def _aexecute(self, command: str, timeout: int) -> ExecuteResponse:
        session = await self._ensure_session()
        result: CallToolResult = await session.call_tool(
            "execute_command",
            {"command": command, "timeout": timeout},
        )
        return self._parse_tool_result(result)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Upload files to the sandbox via base64-encoded shell commands.

        Since Marcopolo has no native file upload MCP tool, we encode file
        content as base64 and pipe it through ``execute()``.
        """
        responses: list[FileUploadResponse] = []
        for path, content in files:
            try:
                b64 = base64.b64encode(content).decode("ascii")
                # Use printf + base64 -d; heredoc for large files to avoid ARG_MAX
                if len(b64) < 100_000:
                    cmd = (
                        f"mkdir -p \"$(dirname '{path}')\" && "
                        f"printf '%s' '{b64}' | base64 -d > '{path}'"
                    )
                else:
                    cmd = (
                        f"mkdir -p \"$(dirname '{path}')\" && "
                        f"base64 -d > '{path}' << 'B64EOF'\n{b64}\nB64EOF"
                    )
                result = self.execute(cmd)
                if result.exit_code != 0:
                    responses.append(FileUploadResponse(path=path, error="permission_denied"))
                else:
                    responses.append(FileUploadResponse(path=path))
            except Exception as exc:
                logger.warning("upload_files failed for %s: %s", path, exc)
                responses.append(FileUploadResponse(path=path, error="invalid_path"))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Download files from the sandbox via base64-encoded shell commands."""
        responses: list[FileDownloadResponse] = []
        for path in paths:
            try:
                result = self.execute(f"base64 '{path}' 2>&1")
                stderr_lower = result.output.lower() if result.output else ""

                if result.exit_code != 0:
                    error: FileOperationError = "file_not_found"
                    if "is a directory" in stderr_lower:
                        error = "is_directory"
                    elif "permission denied" in stderr_lower:
                        error = "permission_denied"
                    elif "no such file" in stderr_lower:
                        error = "file_not_found"
                    responses.append(FileDownloadResponse(path=path, error=error))
                else:
                    # Strip any trailing whitespace/newlines from base64 output
                    raw_b64 = result.output.strip()
                    content = base64.b64decode(raw_b64)
                    responses.append(FileDownloadResponse(path=path, content=content))
            except Exception as exc:
                logger.warning("download_files failed for %s: %s", path, exc)
                responses.append(FileDownloadResponse(path=path, error="file_not_found"))
        return responses

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _aclose(self) -> None:
        """Tear down MCP session and transport (async)."""
        # Close in reverse order of creation
        for ctx in reversed(self._cleanup_funcs):
            try:
                await ctx.__aexit__(None, None, None)
            except Exception:
                logger.debug("Error during cleanup", exc_info=True)
        self._cleanup_funcs.clear()
        self._session = None

    def close(self) -> None:
        """Tear down MCP session and stop the background event loop."""
        if self._loop is not None and self._loop.is_running():
            try:
                self._run_async(self._aclose())
            except Exception:
                logger.debug("Error during async close", exc_info=True)
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._loop_thread is not None:
                self._loop_thread.join(timeout=5)
            self._loop = None
            self._loop_thread = None

    def __enter__(self) -> MarcopoloSandbox:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    async def __aenter__(self) -> MarcopoloSandbox:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if self._loop is not None and self._loop.is_running():
                self._loop.call_soon_threadsafe(self._loop.stop)
        except Exception:
            pass

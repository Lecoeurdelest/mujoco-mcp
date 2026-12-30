import logging
from contextlib import suppress
from contextvars import ContextVar

import anyio
import anyio.from_thread
from anyio.abc import ObjectReceiveStream, ObjectSendStream
from mcp.types import JSONRPCError, JSONRPCNotification, JSONRPCRequest, JSONRPCResponse

_SCOPES: ContextVar[dict] = ContextVar("mujoco_mcp_cancel_scopes")

logger = logging.getLogger(__name__)


class _Inbox(ObjectReceiveStream):
    def __init__(self, stream, scopes: dict):
        self._stream = stream
        self._scopes = scopes

    async def receive(self):
        while True:
            try:
                message = await self._stream.receive()
            except (anyio.EndOfStream, anyio.ClosedResourceError):
                for scope in self._scopes.values():
                    scope.cancel()
                raise
            root = None if isinstance(message, Exception) else message.message.root
            if isinstance(root, JSONRPCNotification) and root.method == "notifications/cancelled":
                request_id = (root.params or {}).get("requestId")
                if isinstance(request_id, (int, str)) and request_id in self._scopes:
                    self._scopes[request_id].cancel()
                continue
            if isinstance(root, JSONRPCRequest):
                if root.id in self._scopes:
                    logger.warning("Ignored a %s request that reuses the id of a call in progress", root.method)
                    continue
                if root.method == "tools/call":
                    self._scopes[root.id] = anyio.CancelScope()
            return message

    async def aclose(self) -> None:
        await self._stream.aclose()


class _Outbox(ObjectSendStream):
    def __init__(self, stream, scopes: dict):
        self._stream = stream
        self._scopes = scopes

    async def send(self, message) -> None:
        root = message.message.root
        if isinstance(root, JSONRPCResponse | JSONRPCError):
            self._scopes.pop(root.id, None)
        with suppress(anyio.ClosedResourceError, anyio.BrokenResourceError):
            await self._stream.send(message)

    async def aclose(self) -> None:
        await self._stream.aclose()


def take_over_cancellation(server) -> None:
    serve = server.run

    async def run(read_stream, write_stream, *args, **kwargs):
        scopes: dict = {}
        _SCOPES.set(scopes)
        await serve(_Inbox(read_stream, scopes), _Outbox(write_stream, scopes), *args, **kwargs)

    server.run = run


def request_scope(server) -> anyio.CancelScope:
    scopes = _SCOPES.get(None)
    if scopes is None:
        return anyio.CancelScope()
    return scopes.get(server.request_context.request_id) or anyio.CancelScope()


def check_cancelled() -> None:
    try:
        anyio.from_thread.check_cancelled()
    except RuntimeError:
        pass

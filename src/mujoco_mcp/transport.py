import contextlib
import ipaddress
import logging
import os
import re
import signal
import sys
import threading
from argparse import ArgumentTypeError
from collections.abc import Callable
from io import BufferedWriter, TextIOWrapper

import anyio
import uvicorn
from mcp.server.stdio import stdio_server
from mcp.server.transport_security import TransportSecuritySettings

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
MAX_REQUEST_BYTES = 64 * 2**20
DRAIN_SECONDS = 3
STOP_SECONDS = 6.0
CLOSE_SECONDS = 2.0

logger = logging.getLogger(__name__)


def host_name(text: str) -> str:
    name = text.strip().lower()
    with contextlib.suppress(ValueError):
        return f"[{ipaddress.IPv6Address(name.removeprefix('[').removesuffix(']')).compressed}]"
    if not re.fullmatch(r"[a-z0-9_.-]+", name):
        raise ArgumentTypeError(f"'{text}' must be a host name or IP address without scheme, port or path")
    return name


def security_settings(host: str, allowed_hosts: list[str]) -> TransportSecuritySettings:
    if host not in LOOPBACK_HOSTS and not allowed_hosts:
        logger.warning(
            "Listening on %s but only loopback Host headers are accepted; "
            "pass --allowed-host NAME for each name or address remote clients use.", host,
        )
    names = ["127.0.0.1", "localhost", "[::1]", *allowed_hosts]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[h for n in names for h in (n, f"{n}:*")],
        allowed_origins=[o for n in names for s in ("http", "https") for o in (f"{s}://{n}", f"{s}://{n}:*")],
    )


def _with_lowercase_host(app):
    async def wrapped(scope, receive, send):
        if scope["type"] == "http":
            headers = [(k, v.lower() if k in (b"host", b"origin") else v) for k, v in scope["headers"]]
            scope = {**scope, "headers": headers}
        await app(scope, receive, send)

    return wrapped


class _HttpServer(uvicorn.Server):
    def handle_exit(self, sig, frame) -> None:
        super().handle_exit(sig, frame)
        signal.signal(sig, signal.SIG_DFL)
        deadline = threading.Timer(STOP_SECONDS, signal.raise_signal, [sig])
        deadline.daemon = True
        deadline.start()


def claim_stdout() -> BufferedWriter:
    if sys.stderr is None:
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
    messages = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    return messages


async def _serve_stdio(server, messages: BufferedWriter) -> None:
    stdin = anyio.wrap_file(TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace"))
    stdout = anyio.wrap_file(TextIOWrapper(messages, encoding="utf-8"))
    async with stdio_server(stdin=stdin, stdout=stdout) as (incoming, outgoing):
        await server.run(incoming, outgoing, server.create_initialization_options())


def run_stdio(mcp, messages: BufferedWriter) -> None:
    anyio.run(_serve_stdio, mcp._mcp_server, messages)


def run_http(mcp, host: str, port: int, allowed_hosts: list[str]) -> None:
    mcp.settings.host, mcp.settings.port = host, port
    mcp.settings.transport_security = security_settings(host, allowed_hosts)
    if hasattr(mcp.settings, "max_request_body_size"):
        mcp.settings.max_request_body_size = MAX_REQUEST_BYTES
    config = uvicorn.Config(
        _with_lowercase_host(mcp.streamable_http_app()), host=host, port=port,
        log_config=None, timeout_graceful_shutdown=DRAIN_SECONDS,
    )
    anyio.run(_HttpServer(config).serve)


def stop_on_interrupt() -> None:
    with contextlib.suppress(ValueError):
        signal.signal(signal.SIGINT, signal.SIG_DFL)


def leave(close_viewer: Callable[[], None], code: int) -> None:
    closer = threading.Thread(target=close_viewer, daemon=True)
    closer.start()
    closer.join(CLOSE_SECONDS)
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os._exit(code)

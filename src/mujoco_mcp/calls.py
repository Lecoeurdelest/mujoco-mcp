import asyncio
import contextlib
import difflib
import functools
import json
import re
import reprlib
from dataclasses import dataclass, field

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.server import Settings
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import ConfigDict, ValidationError

from .cancellation import request_scope, take_over_cancellation
from .sessions import session_limit

MAX_MESSAGE = 2000
MAX_ARGUMENTS = 4
MAX_PROBLEMS = 3
MAX_LISTED = 5
SUBJECT = re.compile(r"(Input|List|String|Dictionary|Number|Value) should ")
UNION_BRANCH = re.compile(
    r"(list|dict|tuple|set|union|nullable|function|json|literal|constrained)[\[\-].*|float|int|str|bool"
)

_echo = reprlib.Repr()
_echo.maxstring = _echo.maxother = 60
_echo.maxlist = _echo.maxdict = 3
_echo.maxlevel = 2


@dataclass
class _Queue:
    order: asyncio.Lock = field(default_factory=asyncio.Lock)
    calls: int = 0


_QUEUES: dict[str, _Queue] = {}


@functools.cache
def _limiter() -> anyio.CapacityLimiter:
    return anyio.CapacityLimiter(max(40, session_limit() + 8))


@contextlib.asynccontextmanager
async def _turn(session_id: str):
    queue = _QUEUES.setdefault(session_id, _Queue())
    queue.calls += 1
    try:
        async with queue.order:
            yield
    finally:
        queue.calls -= 1
        if not queue.calls:
            del _QUEUES[session_id]


def is_busy(session_id: str) -> bool:
    return session_id in _QUEUES


def clean_text(text: str) -> str:
    return text.encode("utf-8", "replace").decode()


def _surrogate_path(value, path: str = "") -> str | None:
    if isinstance(value, str):
        try:
            value.encode()
        except UnicodeEncodeError:
            return path
    elif isinstance(value, dict):
        for key, item in value.items():
            where = f"{path}.{clean_text(str(key))}" if path else clean_text(str(key))
            found = _surrogate_path(str(key), where) or _surrogate_path(item, where)
            if found:
                return found
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found = _surrogate_path(item, f"{path}[{index}]")
            if found:
                return found
    return None


def _place(loc) -> tuple:
    return tuple(part for part in loc if isinstance(part, int) or not UNION_BRANCH.fullmatch(part))


def _label(place) -> str:
    return "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in place).removeprefix(".")


def _unknown_fields(names: list[str], owner: str, accepted: list[str]) -> str:
    kind = "field" if "." in owner else "argument"
    close = [match for name in names for match in difflib.get_close_matches(name, accepted, n=1)]
    more = len(names) - MAX_LISTED
    listed = ", ".join(repr(name) for name in names[:MAX_LISTED]) + (f" and {more} more" if more > 0 else "")
    hint = f" Did you mean {' or '.join(repr(name) for name in dict.fromkeys(close))}?" if close else ""
    return f"Unknown {kind}{'s' * (len(names) > 1)} {listed}.{hint} {owner} accepts: {', '.join(accepted)}."


def _describe_argument(tool, argument: str, errors: list[dict]) -> str:
    field = tool.fn_metadata.arg_model.model_fields[argument]
    places: dict[tuple, list[dict]] = {}
    for error in errors:
        places.setdefault(_place(error["loc"]), []).append(error)
    outer = {place[:size] for place in places for size in range(1, len(place))}
    missing = [_label(place) for place, group in places.items() if group[0]["type"] == "missing"]
    unknown = [str(place[-1]) for place, group in places.items() if group[0]["type"] == "extra_forbidden"]
    problems = [f"Missing {', '.join(missing)}."] if missing else []
    if unknown:
        problems.append(_unknown_fields(unknown, f"{tool.name}.{argument}", list(field.annotation.model_fields)))
    for place, group in places.items():
        if place in outer or group[0]["type"] in ("missing", "extra_forbidden"):
            continue
        messages = dict.fromkeys(SUBJECT.sub("", error["msg"]) for error in group)
        if all(message.startswith("be ") for message in messages):
            text = "should be " + " or ".join(message.removeprefix("be ") for message in messages)
        else:
            text = "; ".join(f"should {m}" if SUBJECT.match(e["msg"]) else m for m, e in zip(messages, group))
        problems.append(f"{_label(place)} {text}, got {_echo.repr(group[0]['input'])}.")
    more = len(problems) - MAX_PROBLEMS
    explained = field.description and errors[0]["type"] != "missing"
    return " ".join([
        *problems[:MAX_PROBLEMS],
        *([f"And {more} more problem(s) in {argument}."] if more > 0 else []),
        *([f"Expected {argument}: {field.description}."] if explained else []),
    ])


def _explain(tool, error: ValidationError) -> str:
    accepted = list(tool.fn_metadata.arg_model.model_fields)
    arguments: dict[str, list[dict]] = {}
    for item in error.errors(include_url=False, include_context=False):
        arguments.setdefault(str(item["loc"][0]) if item["loc"] else "", []).append(item)
    unknown = [name for name in arguments if name not in accepted]
    known = [name for name in arguments if name in accepted][:MAX_ARGUMENTS]
    return " ".join([
        *([_unknown_fields(unknown, tool.name, accepted)] if unknown else []),
        *(_describe_argument(tool, name, arguments[name]) for name in known),
    ])


class Server(FastMCP):
    def __init__(self, *args, **kwargs):
        Settings.model_config["env_file"] = None
        super().__init__(*args, **kwargs)
        take_over_cancellation(self._mcp_server)

    async def call_tool(self, name, arguments):
        with request_scope(self._mcp_server):
            return await self._run_tool(name, arguments)
        raise ToolError(f"{name} was cancelled before it finished, so it changed nothing.")

    async def _run_tool(self, name, arguments):
        path = _surrogate_path(arguments)
        if path is not None:
            raise ToolError(f"Argument {path or name} contains half of a surrogate pair; send valid Unicode text.")
        try:
            return await super().call_tool(name, arguments)
        except ToolError as exc:
            text = str(exc)
            if isinstance(exc.__cause__, ValidationError):
                tool = self._tool_manager.get_tool(name)
                if tool is not None and exc.__cause__.title == tool.fn_metadata.arg_model.__name__:
                    text = f"Error executing tool {name}: {_explain(tool, exc.__cause__)}"
            text = clean_text(text)
            if len(text) > MAX_MESSAGE:
                text = f"{text[:MAX_MESSAGE]}... ({len(text) - MAX_MESSAGE} more characters)"
            raise ToolError(text) from exc

    def session_tool(self, annotations: ToolAnnotations):
        def register(fn):
            @functools.wraps(fn)
            async def handler(**kwargs) -> CallToolResult:
                session_id = kwargs.get("session_id")
                async with _turn(session_id) if session_id else contextlib.nullcontext():
                    return await anyio.to_thread.run_sync(lambda: _tool_result(fn(**kwargs)), limiter=_limiter())

            self.tool(name=fn.__name__, annotations=annotations, structured_output=False)(handler)
            self._reject_unknown_arguments(fn.__name__)
            return fn

        return register

    def _reject_unknown_arguments(self, name: str) -> None:
        tool = self._tool_manager.get_tool(name)
        lenient = tool.fn_metadata.arg_model
        if not lenient.model_fields:
            return
        strict = type(lenient.__name__, (lenient,), {
            "__module__": lenient.__module__, "model_config": ConfigDict(extra="forbid"),
        })
        tool.fn_metadata.arg_model = strict
        tool.parameters = _without_titles(strict.model_json_schema(by_alias=True))


def _without_titles(schema):
    if isinstance(schema, dict):
        return {k: _without_titles(v) for k, v in schema.items() if k != "title" or not isinstance(v, str)}
    return [_without_titles(v) for v in schema] if isinstance(schema, list) else schema


def _tool_result(result) -> CallToolResult:
    payload, *extra = result if isinstance(result, tuple) else (result,)
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return CallToolResult(content=[TextContent(type="text", text=text), *extra], structuredContent=payload)

import logging
import os
import tempfile
from contextlib import suppress
from pathlib import Path

logger = logging.getLogger(__name__)
_start = Path()


def typed_path(text: str) -> Path:
    return _start / Path(text).expanduser()


def leave_read_only_folder() -> None:
    global _start
    if os.access(os.curdir, os.W_OK):
        return
    with suppress(OSError):
        _start = Path.cwd() / _start
        os.chdir(tempfile.gettempdir())
        logger.info("%s is read-only; files saved from the viewer window go to %s", _start, Path.cwd())

import logging
import os
import tempfile
from contextlib import suppress
from pathlib import Path

SCREENSHOT = "screenshot.png"

logger = logging.getLogger(__name__)


def _current() -> Path | None:
    with suppress(OSError):
        return Path.cwd()
    return None


_start = _current() or Path(os.sep)
_moved = False
_made: str | None = None


def _takes_screenshots(folder: Path) -> bool:
    picture = folder / SCREENSHOT
    if os.path.lexists(picture) and not (os.path.isfile(picture) and os.access(picture, os.W_OK)):
        return False
    return os.access(folder, os.W_OK | os.X_OK)


def typed_path(text: str) -> Path:
    path = Path(text).expanduser()
    folder = None if _moved else _current()
    if folder is None:
        return _start / path
    return path if _takes_screenshots(Path()) else folder / path


def leave_unusable_folder() -> None:
    global _start, _moved, _made
    folder = _current()
    if folder and _takes_screenshots(Path()):
        return
    if not _moved:
        _start, _moved = folder or _start, True
    with suppress(OSError):
        if _takes_screenshots(_start):
            os.chdir(_start)
            return
        _made = tempfile.mkdtemp(prefix="mujoco-mcp-")
        os.chdir(_made)
        logger.info("Files saved from the viewer window go to %s, because the start folder cannot be written", _made)


def remove_unused_folder() -> None:
    if _made:
        with suppress(OSError):
            os.rmdir(_made)

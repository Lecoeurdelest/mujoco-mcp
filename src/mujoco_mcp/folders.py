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


_start = _current()
_moved = False
_made: str | None = None


def _takes_screenshots(folder: Path) -> bool:
    picture = folder / SCREENSHOT
    if os.path.lexists(picture) and not (os.path.isfile(picture) and os.access(picture, os.W_OK)):
        return False
    return os.access(folder, os.W_OK | os.X_OK)


def typed_path(text: str) -> Path:
    path, folder = Path(text).expanduser(), _current()
    if _moved or folder is None:
        return (_start or Path(os.sep)) / path
    reachable = os.access(folder, os.X_OK)
    return folder / path if reachable and not _takes_screenshots(folder) else path


def leave_unusable_folder() -> None:
    global _start, _moved, _made
    folder = _current()
    if folder and _takes_screenshots(folder):
        return
    if not _moved:
        _start, _moved = folder or _start, True
    with suppress(OSError):
        if _start and _takes_screenshots(_start):
            os.chdir(_start)
            return
        _made = tempfile.mkdtemp(prefix="mujoco-mcp-")
        os.chdir(_made)
        logger.info("Files saved from the viewer window go to %s, because the start folder cannot take them", _made)


def remove_unused_folder() -> None:
    if _made:
        with suppress(OSError):
            os.rmdir(_made)

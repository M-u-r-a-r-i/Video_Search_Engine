"""Shared media-tool discovery and processing errors."""

import logging
import shutil
import sys

logger = logging.getLogger(__name__)

class ProcessingError(Exception):
    """A user-facing problem with the input video or the environment."""

def _find_tool(name: str) -> str | None:
    """Return the absolute path to an ffmpeg-suite executable, or None."""
    found = shutil.which(name)
    if found:
        return found

    # On Windows the current process may have inherited a stale PATH.
    # Read the *live* User + Machine PATH from the registry and search there.
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment") as key:
                machine = winreg.QueryValueEx(key, "Path")[0]
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
                user = winreg.QueryValueEx(key, "Path")[0]
            return shutil.which(name, path=f"{machine};{user}")
        except OSError:
            logger.debug("Registry PATH lookup for %s failed", name, exc_info=True)
    return None


FFMPEG_CMD = _find_tool("ffmpeg")
FFPROBE_CMD = _find_tool("ffprobe")


def check_ffmpeg() -> None:
    """Raise :class:`ProcessingError` if ffmpeg/ffprobe are not installed."""
    if not FFMPEG_CMD or not FFPROBE_CMD:
        raise ProcessingError(
            "FFmpeg was not found. Install it (see the README) and restart the app."
        )

"""ffmpeg discovery, probing and subprocess helpers."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from typing import List, Optional


class FFmpegError(RuntimeError):
    pass


def ffmpeg_path() -> str:
    """Locate an ffmpeg binary: $VGT_FFMPEG, PATH, then imageio-ffmpeg."""
    override = os.environ.get("VGT_FFMPEG")
    if override and os.path.exists(override):
        return override
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # pragma: no cover - optional dependency
        pass
    raise FFmpegError(
        "ffmpeg not found. Install it (apt install ffmpeg), set VGT_FFMPEG, "
        "or `pip install imageio-ffmpeg`."
    )


def ffprobe_path() -> Optional[str]:
    override = os.environ.get("VGT_FFPROBE")
    if override and os.path.exists(override):
        return override
    return shutil.which("ffprobe")


def run(cmd: List[str], timeout: Optional[int] = None) -> str:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-25:])
        raise FFmpegError(f"command failed ({proc.returncode}): {' '.join(cmd[:3])} ...\n{tail}")
    return proc.stdout


_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)")


def probe_duration(path: str) -> float:
    """Return media duration in seconds.

    Uses ffprobe when available, otherwise parses `ffmpeg -i` output.
    """
    probe = ffprobe_path()
    if probe:
        out = run(
            [
                probe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                path,
            ]
        )
        try:
            return max(0.0, float(out.strip().splitlines()[0]))
        except (ValueError, IndexError):
            pass
    proc = subprocess.run(
        [ffmpeg_path(), "-hide_banner", "-i", path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    match = _DURATION_RE.search(proc.stderr or "")
    if not match:
        return 0.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def has_filter(name: str) -> bool:
    try:
        out = run([ffmpeg_path(), "-hide_banner", "-filters"])
    except FFmpegError:
        return False
    return bool(re.search(rf"\s{re.escape(name)}\s", out))

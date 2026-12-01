"""Video rendering: Ken-Burns clips, captions, transitions and music.

Everything here is plain ffmpeg with libx264/aac, so it runs on any machine
that has an ffmpeg binary (see ffmpeg_tools.ffmpeg_path).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

from .ffmpeg_tools import FFmpegError, ffmpeg_path, probe_duration, run

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]

TRANSITIONS = {"fade", "dissolve", "wipeleft", "wiperight", "slideleft", "slideright",
               "smoothleft", "smoothright", "circleopen", "circleclose", "pixelize"}


def resolve_font(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and os.path.exists(explicit):
        return explicit
    env = os.environ.get("VGT_FONT")
    if env and os.path.exists(env):
        return env
    for candidate in FONT_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    return None


def _escape_filter_path(path: str) -> str:
    return path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def wrap_text(text: str, max_chars: int) -> str:
    words = (text or "").split()
    if not words:
        return ""
    lines: List[str] = []
    current: List[str] = []
    length = 0
    for word in words:
        extra = len(word) + (1 if current else 0)
        if current and length + extra > max_chars:
            lines.append(" ".join(current))
            current = [word]
            length = len(word)
        else:
            current.append(word)
            length += extra
    if current:
        lines.append(" ".join(current))
    return "\n".join(lines)


def _motion_expr(motion: str, frames: int) -> str:
    if motion == "zoom_in":
        z = "min(zoom+0.0016,1.18)"
    elif motion == "zoom_out":
        z = "if(lte(on,1),1.18,max(zoom-0.0016,1.0))"
    else:
        z = "1.10"
    if motion == "pan_left":
        x = f"(iw-iw/zoom)*(1-on/{max(1, frames - 1)})"
    elif motion == "pan_right":
        x = f"(iw-iw/zoom)*(on/{max(1, frames - 1)})"
    elif motion == "pan_up":
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"  # handled below
    else:
        x = "iw/2-(iw/zoom/2)"
    if motion == "pan_up":
        y = f"(ih-ih/zoom)*(1-on/{max(1, frames - 1)})"
    elif motion == "pan_down":
        y = f"(ih-ih/zoom)*(on/{max(1, frames - 1)})"
    else:
        y = "ih/2-(ih/zoom/2)"
    return f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={{w}}x{{h}}:fps={{fps}}"


def build_clip(
    image: str,
    audio: Optional[str],
    out: str,
    *,
    width: int,
    height: int,
    fps: int,
    motion: str = "zoom_in",
    duration: Optional[float] = None,
    caption: str = "",
    cfg: Optional[Dict[str, Any]] = None,
    workdir: Optional[str] = None,
) -> float:
    """Render one Ken-Burns clip with narration + burned-in caption."""
    cfg = cfg or {}
    captions = cfg.get("captions") or {}
    render_cfg = cfg.get("render") or {}

    if duration is None:
        duration = probe_duration(audio) if audio else 0.0
        duration = max(1.2, duration + 0.35)
    duration = round(float(duration), 3)
    frames = max(1, int(round(duration * fps)))

    pre_w = max(width * 2, int(width * 1.5))
    pre_h = max(height * 2, int(height * 1.5))
    zoom = _motion_expr(motion, frames).format(w=width, h=height, fps=fps)
    filters = [
        f"[0:v]scale={pre_w}:{pre_h}:force_original_aspect_ratio=increase,"
        f"crop={pre_w}:{pre_h},setsar=1,{zoom},format=yuv420p[v]"
    ]
    vlabel = "v"

    if captions.get("enabled", True) and caption.strip():
        font = resolve_font(captions.get("font"))
        if font:
            size = max(18, int(float(captions.get("size", 54)) * height / 1920))
            max_chars = int(captions.get("max_chars", 34))
            # keep lines inside the frame without measuring glyphs
            budget = max(12, int(width / (size * 0.66)))
            text = wrap_text(caption, min(max_chars, budget))
            cap_dir = workdir or os.path.dirname(out) or "."
            textfile = os.path.join(cap_dir, f".caption_{os.path.basename(out)}.txt")
            with open(textfile, "w", encoding="utf-8") as fh:
                fh.write(text)
            fade_in, fade_out = 0.25, 0.45
            alpha = (
                f"if(lt(t,{fade_in}),t/{fade_in},"
                f"if(gt(t,{duration - fade_out}),max(0,({duration}-t)/{fade_out}),1))"
            )
            y = float(captions.get("y", 0.78))
            draw = (
                f"drawtext=fontfile='{_escape_filter_path(font)}'"
                f":textfile='{_escape_filter_path(textfile)}'"
                f":fontcolor={captions.get('color', 'white')}"
                f":fontsize={size}"
                f":borderw={int(captions.get('stroke', 3))}"
                f":bordercolor={captions.get('stroke_color', 'black')}"
                f":line_spacing={max(2, size // 3)}"
                f":x=(w-text_w)/2:y=h*{y}-text_h/2"
                f":alpha='{alpha}'"
            )
            filters.append(f"[{vlabel}]{draw}[vcap]")
            vlabel = "vcap"

    if audio and os.path.exists(audio):
        filters.append(
            f"[1:a]aresample=44100,apad,atrim=0:{duration},asetpts=N/SR/TB[a]"
        )
    else:
        filters.append(f"anullsrc=r=44100:cl=stereo,atrim=0:{duration}[a]")

    cmd = [
        ffmpeg_path(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", image,
    ]
    if audio and os.path.exists(audio):
        cmd += ["-i", audio]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", f"[{vlabel}]", "-map", "[a]",
        "-c:v", "libx264",
        "-preset", str(render_cfg.get("preset", "veryfast")),
        "-crf", str(render_cfg.get("crf", 20)),
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
        "-c:a", "aac",
        "-b:a", str(render_cfg.get("audio_bitrate", "192k")),
        "-ar", "44100", "-ac", "2",
        "-t", str(duration),
        "-movflags", "+faststart",
        out,
    ]
    run(cmd)
    if not os.path.exists(out):
        raise FFmpegError(f"clip was not produced: {out}")
    return probe_duration(out) or duration


def assemble(
    clips: Sequence[str],
    out: str,
    *,
    cfg: Dict[str, Any],
    durations: Optional[Sequence[float]] = None,
) -> float:
    """Join clips with optional cross-transitions and encode the master."""
    clips = list(clips)
    if not clips:
        raise FFmpegError("no clips to assemble")
    render_cfg = cfg.get("render") or {}
    trans_cfg = cfg.get("transitions") or {}
    transition = str(trans_cfg.get("type", "fade"))
    if transition not in TRANSITIONS:
        transition = "fade"

    durations = list(durations or [])
    while len(durations) < len(clips):
        durations.append(probe_duration(clips[len(durations)]))

    cmd = [ffmpeg_path(), "-y", "-hide_banner", "-loglevel", "error"]
    for clip in clips:
        cmd += ["-i", clip]

    n = len(clips)
    filters: List[str] = []
    if n == 1 or transition == "none":
        chain = "".join(f"[{i}:v][{i}:a]" for i in range(n))
        filters.append(f"{chain}concat=n={n}:v=1:a=1[vout][aout]")
    else:
        overlap = float(trans_cfg.get("duration", 0.35))
        overlap = max(0.05, min(overlap, min(durations) / 2.0))
        vcur = "0:v"
        acc = durations[0]
        for i in range(1, n):
            offset = max(0.0, acc - overlap)
            label = f"vx{i}"
            filters.append(
                f"[{vcur}][{i}:v]xfade=transition={transition}"
                f":duration={overlap}:offset={offset:.3f}[{label}]"
            )
            acc = acc - overlap + durations[i]
            vcur = label
        filters.append(f"[{vcur}]format=yuv420p[vout]")

        acur = "0:a"
        for i in range(1, n):
            label = f"ax{i}"
            filters.append(f"[{acur}][{i}:a]acrossfade=d={overlap}:c1=tri:c2=tri[{label}]")
            acur = label
        filters.append(f"[{acur}]anull[aout]")

    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264",
        "-preset", str(render_cfg.get("preset", "veryfast")),
        "-crf", str(render_cfg.get("crf", 20)),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", str(render_cfg.get("audio_bitrate", "192k")),
        "-movflags", "+faststart",
        out,
    ]
    run(cmd)
    return probe_duration(out)


def add_music(video: str, music: str, out: str, *, volume: float = 0.12) -> str:
    """Mix a looping music bed under the narration, ducking by simple gain."""
    cmd = [
        ffmpeg_path(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", video,
        "-stream_loop", "-1", "-i", music,
        "-filter_complex",
        f"[1:a]volume={volume}[bed];"
        f"[0:a][bed]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        out,
    ]
    run(cmd)
    return out

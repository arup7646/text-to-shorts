"""Video rendering: Ken-Burns clips, captions, transitions and music.

Everything here is plain ffmpeg with libx264/aac, so it runs on any machine
that has an ffmpeg binary (see ffmpeg_tools.ffmpeg_path).
"""
from __future__ import annotations

import os
import shutil
from typing import Any, Dict, List, Optional, Sequence

from .ffmpeg_tools import FFmpegError, ffmpeg_path, probe_duration, run

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]

TRANSITIONS = {
    "fade", "fadeblack", "fadewhite", "fadegrays", "dissolve", "pixelize",
    "wipeleft", "wiperight", "wipeup", "wipedown", "wipetl", "wipetr",
    "wipebl", "wipebr", "slideleft", "slideright", "slideup", "slidedown",
    "smoothleft", "smoothright", "smoothup", "smoothdown", "circlecrop",
    "rectcrop", "circleopen", "circleclose", "vertopen", "vertclose",
    "horzopen", "horzclose", "radial", "distance", "squeezeh", "squeezev",
    "zoomin", "hblur", "hlslice", "hrslice", "vuslice", "vdslice",
    "diagtl", "diagtr", "diagbl", "diagbr",
}

# The app ships ~70 GPU transitions with stable names. Map each catalogue name
# onto the closest ffmpeg xfade transition so imported presets keep working.
_TRANSITION_ALIASES = {
    "angular": "radial",
    "bounce": "smoothup",
    "bowtiehorizontal": "horzopen",
    "bowtievertical": "vertopen",
    "burn": "fadeblack",
    "butterflywavescrawler": "hblur",
    "cannabisleaf": "radial",
    "circlecrop": "circlecrop",
    "circle": "circleopen",
    "circleopen": "circleopen",
    "colorphase": "fade",
    "colourdistance": "distance",
    "crazyparametricfun": "hblur",
    "crosszoom": "zoomin",
    "crosshatch": "pixelize",
    "crosswarp": "smoothleft",
    "cube": "squeezeh",
    "directional": "slideleft",
    "directionalwarp": "smoothleft",
    "directionalwipe": "wipeleft",
    "doomscreen": "fadeblack",
    "doomscreentransition": "fadeblack",
    "doorway": "vertopen",
    "dreamy": "dissolve",
    "dreamyzoom": "zoomin",
    "fade": "fade",
    "fadecolor": "fadeblack",
    "fadegrayscale": "fadegrays",
    "flyeye": "radial",
    "glitchdisplace": "pixelize",
    "glitchmemories": "hblur",
    "heart": "circleopen",
    "hexagonalize": "pixelize",
    "invertedpagecurl": "smoothup",
    "kaleidoscope": "radial",
    "linearblur": "hblur",
    "luminancemelt": "fadegrays",
    "morph": "dissolve",
    "mosaic": "pixelize",
    "multiplyblend": "dissolve",
    "perlin": "hblur",
    "pinwheel": "radial",
    "polarfunction": "radial",
    "polkadotscurtain": "pixelize",
    "radial": "radial",
    "ripple": "hblur",
    "rotatescalefade": "zoomin",
    "simplezoom": "zoomin",
    "squeeze": "squeezeh",
    "stereoviewer": "horzopen",
    "swap": "fade",
    "swirl": "radial",
    "undulatingburnout": "fadeblack",
    "waterdrop": "hblur",
    "wind": "smoothleft",
    "windowblinds": "pixelize",
    "windowslice": "wipeleft",
    "wipedown": "wipedown",
    "wipeleft": "wipeleft",
    "wiperight": "wiperight",
    "wipeup": "wipeup",
    "zoominbottomleft": "diagbl",
    "zoominbottomright": "diagbr",
    "zoomincircles": "circleopen",
    "zoomintopleft": "diagtl",
    "zoomintopright": "diagtr",
    "zoomin": "zoomin",
}


def resolve_transition(name: str, default: str = "fade") -> str:
    """Normalise a preset/app transition name to an ffmpeg xfade name."""
    key = "".join(ch for ch in str(name or "").lower() if ch.isalnum())
    if not key:
        return default
    if key == "none":
        return "none"
    if key in TRANSITIONS:
        return key
    return _TRANSITION_ALIASES.get(key, default)


def transition_names() -> List[str]:
    return sorted(set(TRANSITIONS) | set(_TRANSITION_ALIASES))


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


def _motion_expr(motion: str, frames: int, strength: float = 1.0) -> str:
    strength = max(0.05, min(4.0, float(strength or 1.0)))
    delta = 0.18 * strength
    zoom_max = 1.0 + delta
    step = delta / max(1, frames)
    if motion == "zoom_in":
        z = f"min(zoom+{step:.6f},{zoom_max:.4f})"
    elif motion == "zoom_out":
        z = f"if(lte(on,1),{zoom_max:.4f},max(zoom-{step:.6f},1.0))"
    elif motion in ("pan_left", "pan_right", "pan_up", "pan_down"):
        z = f"{1.0 + 0.10 * strength:.4f}"
    elif motion == "none":
        z = "1.0"
    else:
        z = "1.10"
    if motion == "pan_left":
        x = f"(iw-iw/zoom)*(1-on/{max(1, frames - 1)})"
    elif motion == "pan_right":
        x = f"(iw-iw/zoom)*(on/{max(1, frames - 1)})"
    else:
        x = "iw/2-(iw/zoom/2)"
    if motion == "pan_up":
        y = f"(ih-ih/zoom)*(1-on/{max(1, frames - 1)})"
    elif motion == "pan_down":
        y = f"(ih-ih/zoom)*(on/{max(1, frames - 1)})"
    else:
        y = "ih/2-(ih/zoom/2)"
    return f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={{w}}x{{h}}:fps={{fps}}"


EFFECT_FILTERS = {
    "warm": "colorbalance=rs=.10:gs=.02:bs=-.08",
    "cool": "colorbalance=rs=-.08:gs=.0:bs=.12",
    "mono": "hue=s=0",
    "vignette": "vignette=PI/5",
    "grain": "noise=alls=8:allf=t",
    "contrast": "eq=contrast=1.15:saturation=1.1",
}


def _effect_filter(name: str) -> Optional[str]:
    if not name or name == "none":
        return None
    return EFFECT_FILTERS.get(name)


def audio_tempo_filter(speed: float) -> str:
    """Build an atempo filter chain for a playback speed factor."""
    value = max(0.5, min(4.0, float(speed or 1.0)))
    if abs(value - 1.0) < 1e-4:
        return ""
    factors: List[float] = []
    while value > 2.0:
        factors.append(2.0)
        value /= 2.0
    while value < 0.5:
        factors.append(0.5)
        value /= 0.5
    factors.append(value)
    return ",".join(f"atempo={factor:.6f}" for factor in factors)


def build_clip(
    image: str,
    audio: Optional[str],
    out: str,
    *,
    width: int,
    height: int,
    fps: int,
    motion: str = "zoom_in",
    motion_strength: float = 1.0,
    effect: str = "",
    duration: Optional[float] = None,
    caption: str = "",
    cfg: Optional[Dict[str, Any]] = None,
    workdir: Optional[str] = None,
    audio_speed: float = 1.0,
) -> float:
    """Render one Ken-Burns clip with narration + burned-in caption."""
    cfg = cfg or {}
    captions = cfg.get("captions") or {}
    render_cfg = cfg.get("render") or {}
    padding = float(render_cfg.get("scene_padding", 0.35))
    min_duration = float(render_cfg.get("min_scene_duration", 1.2))
    speed = max(0.5, min(4.0, float(audio_speed or 1.0)))

    if duration is None:
        raw = probe_duration(audio) if audio else 0.0
        if raw > 0:
            duration = max(min_duration, raw / speed + padding)
        else:
            duration = min_duration
    duration = round(float(duration), 3)
    frames = max(1, int(round(duration * fps)))

    pre_w = max(width * 2, int(width * 1.5))
    pre_h = max(height * 2, int(height * 1.5))
    zoom = _motion_expr(motion, frames, motion_strength).format(w=width, h=height, fps=fps)
    filters = [
        f"[0:v]scale={pre_w}:{pre_h}:force_original_aspect_ratio=increase,"
        f"crop={pre_w}:{pre_h},setsar=1,{zoom},format=yuv420p[v]"
    ]
    vlabel = "v"

    effect_filter = _effect_filter(effect)
    if effect_filter:
        filters.append(f"[{vlabel}]{effect_filter}[veffect]")
        vlabel = "veffect"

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
        tempo = audio_tempo_filter(speed)
        tempo_prefix = f"{tempo}," if tempo else ""
        filters.append(
            f"[1:a]{tempo_prefix}aresample=44100,apad,atrim=0:{duration},asetpts=N/SR/TB[a]"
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
    transitions: Optional[Sequence[str]] = None,
) -> float:
    """Join clips with optional cross-transitions and encode the master."""
    clips = list(clips)
    if not clips:
        raise FFmpegError("no clips to assemble")
    render_cfg = cfg.get("render") or {}
    trans_cfg = cfg.get("transitions") or {}
    transition = resolve_transition(trans_cfg.get("type", "fade"), "fade")

    durations = list(durations or [])
    while len(durations) < len(clips):
        durations.append(probe_duration(clips[len(durations)]))

    cmd = [ffmpeg_path(), "-y", "-hide_banner", "-loglevel", "error"]
    for clip in clips:
        cmd += ["-i", clip]

    n = len(clips)
    boundary = list(transitions or [])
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
            name = resolve_transition(
                boundary[i] if i < len(boundary) else transition, transition
            )
            filters.append(
                f"[{vcur}][{i}:v]xfade=transition={name}"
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


def add_music(video: str, music: str, out: str, *, volume: float = 0.12,
              voice_volume: float = 1.0) -> str:
    """Mix a looping music bed under the narration, ducking by simple gain."""
    voice_volume = max(0.0, min(4.0, float(voice_volume)))
    voice = f"[0:a]volume={voice_volume}[voice];" if voice_volume != 1.0 else "[0:a]anull[voice];"
    cmd = [
        ffmpeg_path(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", video,
        "-stream_loop", "-1", "-i", music,
        "-filter_complex",
        f"{voice}[1:a]volume={volume}[bed];"
        f"[voice][bed]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        out,
    ]
    run(cmd)
    return out


def add_title(
    video: str,
    out: str,
    text: str,
    *,
    width: int,
    height: int,
    cfg: Dict[str, Any],
    duration: Optional[float] = None,
) -> str:
    """Burn a title card over the master, positioned by normalized x/y."""
    title_cfg = cfg.get("title") or {}
    font = resolve_font(title_cfg.get("font"))
    if not font or not (text or "").strip():
        shutil.copyfile(video, out)
        return out
    render_cfg = cfg.get("render") or {}
    size = max(20, int(float(title_cfg.get("size", 64)) * height / 1920))
    max_chars = max(8, int(width / (size * 0.62)))
    body = wrap_text(text, max_chars)
    textfile = os.path.join(os.path.dirname(out) or ".", f".title_{os.path.basename(out)}.txt")
    with open(textfile, "w", encoding="utf-8") as fh:
        fh.write(body)
    x = float(title_cfg.get("x", 0.5))
    y = float(title_cfg.get("y", 0.12))
    if duration:
        alpha = f"if(lt(t,0.4),t/0.4,if(gt(t,{duration}-0.6),max(0,({duration}-t)/0.6),1))"
    else:
        alpha = "1"
    draw = (
        f"[0:v]drawtext=fontfile='{_escape_filter_path(font)}'"
        f":textfile='{_escape_filter_path(textfile)}'"
        f":fontcolor={title_cfg.get('color', 'white')}"
        f":fontsize={size}"
        f":borderw={int(title_cfg.get('stroke', 3))}"
        f":bordercolor={title_cfg.get('stroke_color', 'black')}"
        f":line_spacing={max(2, size // 3)}"
        f":x=w*{x}-text_w/2:y=h*{y}-text_h/2"
        f":alpha='{alpha}'[v]"
    )
    run([
        ffmpeg_path(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", video,
        "-filter_complex", draw,
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "libx264",
        "-preset", str(render_cfg.get("preset", "veryfast")),
        "-crf", str(render_cfg.get("crf", 20)),
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-movflags", "+faststart",
        out,
    ])
    return out

"""Command line interface: run, watch, list, styles, doctor."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import providers
from .config import Config, load_style
from .ffmpeg_tools import FFmpegError, ffmpeg_path, has_filter
from .library import Library
from .models import MOTIONS, StylePreset, resolve_motion, slugify
from .pipeline import Pipeline
from .render import resolve_font, resolve_transition, transition_names


def _styles_dir(cfg: Config) -> Optional[Path]:
    candidates: List[Path] = []
    if cfg.get("styles_dir"):
        path = cfg.path(cfg.get("styles_dir"))
        if path:
            candidates.append(path)
    candidates.append(cfg.base_dir / "styles")
    candidates.append(Path(__file__).resolve().parent / "styles")
    candidates.append(Path(__file__).resolve().parent.parent / "examples" / "styles")
    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            return Path(candidate)
    return None


def _library(cfg: Config) -> Library:
    root = cfg.path(cfg.get("project.work_dir", ".vgt")) or Path(".vgt")
    return Library(root / "library.sqlite3")


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> None:
    if getattr(args, "workers", None):
        cfg.data["project"]["workers"] = int(args.workers)
    if getattr(args, "scenes", None):
        cfg.data["script"]["scenes"] = int(args.scenes)
    if getattr(args, "fps", None):
        cfg.data["project"]["fps"] = int(args.fps)
    if getattr(args, "width", None):
        cfg.data["project"]["width"] = int(args.width)
    if getattr(args, "height", None):
        cfg.data["project"]["height"] = int(args.height)
    if getattr(args, "no_captions", False):
        cfg.data.setdefault("captions", {})["enabled"] = False
    if getattr(args, "music", None):
        cfg.data.setdefault("music", {})["path"] = args.music
    if getattr(args, "no_music", False):
        cfg.data.setdefault("music", {})["path"] = None
    if getattr(args, "out", None):
        cfg.data["project"]["out_dir"] = args.out
    if getattr(args, "transition", None):
        cfg.data.setdefault("transitions", {})["type"] = resolve_transition(args.transition)
    if getattr(args, "motion", None):
        motion = resolve_motion(args.motion, default="")
        if not motion:
            raise SystemExit(
                f"unknown motion {args.motion!r}; choose from {', '.join(MOTIONS)}"
            )
        cfg.data.setdefault("style", {})["camera_motion"] = motion
    if getattr(args, "seed", None) is not None:
        cfg.data.setdefault("style", {})["seed"] = int(args.seed)
    if getattr(args, "max_duration", None) is not None:
        cfg.data.setdefault("project", {})["max_duration"] = float(args.max_duration)


def _make_logger(quiet: bool, json_mode: bool):
    def log(message: str) -> None:
        if not quiet and not json_mode:
            print(message, file=sys.stderr, flush=True)

    state = {"stage": None}

    def progress(stage: str, done: int, total: int, message: str = "") -> None:
        if quiet or json_mode:
            return
        if stage != state["stage"]:
            if state["stage"] is not None:
                print(file=sys.stderr)
            state["stage"] = stage
        if total:
            print(f"\r[{stage}] {done}/{total} {message}".rstrip(), end="", file=sys.stderr,
                  flush=True)
            if done >= total:
                print(file=sys.stderr)
                state["stage"] = None

    return log, progress


def cmd_run(args: argparse.Namespace, cfg: Config) -> int:
    log, progress = _make_logger(args.quiet, args.json)
    if args.script == "-":
        script = sys.stdin.read()
        name = args.name
    else:
        path = Path(args.script).expanduser()
        script = path.read_text(encoding="utf-8")
        name = args.name or path.stem
    style: Dict[str, Any] = {}
    if args.style:
        style = load_style(args.style, _styles_dir(cfg))
        log(f"style: {style.get('name', args.style)}")
    pipeline = Pipeline(cfg, log=log, progress=progress)
    project = pipeline.run(script, name=name, style=style)
    _library(cfg).upsert(project)
    if args.json:
        print(json.dumps(
            {
                "slug": project.slug,
                "title": project.title,
                "out_path": project.out_path,
                "scenes": len(project.scenes),
            },
            indent=2,
        ))
    else:
        print(project.out_path)
    return 0


def cmd_watch(args: argparse.Namespace, cfg: Config) -> int:
    log, progress = _make_logger(args.quiet, args.json)
    incoming = Path(args.dir).expanduser().resolve()
    done_dir = incoming / "done"
    failed_dir = incoming / "failed"
    for directory in (incoming, done_dir, failed_dir):
        directory.mkdir(parents=True, exist_ok=True)

    style: Dict[str, Any] = {}
    if args.style:
        style = load_style(args.style, _styles_dir(cfg))
    pipeline = Pipeline(cfg, log=log, progress=progress)
    library = _library(cfg)
    log(f"watching {incoming} ({args.pattern}); Ctrl-C to stop")

    seen: Dict[str, int] = {}
    while True:
        files = sorted(p for p in incoming.glob(args.pattern) if p.is_file())
        for path in files:
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if not args.once:
                # require the file size to be unchanged across one poll
                if seen.get(str(path)) != size:
                    seen[str(path)] = size
                    continue
            try:
                script = path.read_text(encoding="utf-8")
                project = pipeline.run(script, name=path.stem, style=style)
                library.upsert(project)
                shutil.move(str(path), str(done_dir / path.name))
                seen.pop(str(path), None)
                log(f"done: {path.name} -> {project.out_path}")
            except Exception as exc:  # keep watching after a bad job
                log(f"failed: {path.name}: {exc}")
                (failed_dir / f"{path.stem}.error.txt").write_text(str(exc), encoding="utf-8")
                try:
                    shutil.move(str(path), str(failed_dir / path.name))
                except OSError:
                    pass
        if args.once:
            break
        time.sleep(max(1.0, float(args.interval)))
    return 0


def cmd_list(args: argparse.Namespace, cfg: Config) -> int:
    rows = _library(cfg).list(args.limit)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print("no projects yet")
        return 0
    print(f"{'slug':<28} {'status':<8} {'scenes':>6}  out")
    for row in rows:
        print(
            f"{row['slug']:<28} {(row['status'] or ''):<8} "
            f"{row['scenes'] or 0:>6}  {row['out_path'] or ''}"
        )
    return 0


def cmd_styles(args: argparse.Namespace, cfg: Config) -> int:
    directory = Path(args.dir).expanduser() if args.dir else _styles_dir(cfg)
    if not directory or not Path(directory).is_dir():
        print("no styles directory found", file=sys.stderr)
        return 1
    names = sorted(p.stem for p in Path(directory).glob("*.y*ml"))
    if args.json:
        print(json.dumps({"dir": str(directory), "styles": names}, indent=2))
    else:
        print(f"styles in {directory}:")
        for name in names:
            print(f"  {name}")
    return 0


def cmd_import_style(args: argparse.Namespace, cfg: Config) -> int:
    import yaml

    source = Path(args.file).expanduser()
    preset = StylePreset.from_sd_data(source.read_text(encoding="utf-8"))
    if args.name:
        preset.name = args.name
    directory = Path(args.out).expanduser() if args.out else (_styles_dir(cfg) or Path("styles"))
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{slugify(preset.name)}.yaml"
    with open(target, "w", encoding="utf-8") as fh:
        yaml.safe_dump(preset.to_dict(), fh, sort_keys=False, allow_unicode=True)
    print(target)
    return 0


def cmd_export_style(args: argparse.Namespace, cfg: Config) -> int:
    data = load_style(args.style, _styles_dir(cfg))
    preset = StylePreset.from_dict(data)
    payload = json.dumps(preset.to_sd_data(), indent=2)
    if args.out:
        Path(args.out).expanduser().write_text(payload + "\n", encoding="utf-8")
        print(args.out)
    else:
        print(payload)
    return 0


def cmd_transitions(args: argparse.Namespace, cfg: Config) -> int:
    names = transition_names()
    if args.json:
        print(json.dumps({"transitions": names}, indent=2))
    else:
        print("transitions (app names and ffmpeg xfade names):")
        for name in names:
            print(f"  {name}")
    return 0


def cmd_doctor(args: argparse.Namespace, cfg: Config) -> int:
    ok = True
    print(f"python      {sys.version.split()[0]}")
    try:
        binary = ffmpeg_path()
        print(f"ffmpeg      {binary}")
        for name in ("zoompan", "xfade", "acrossfade", "drawtext"):
            present = has_filter(name)
            ok = ok and present
            print(f"  {name:<10} {'yes' if present else 'MISSING'}")
    except FFmpegError as exc:
        ok = False
        print(f"ffmpeg      MISSING ({exc})")
    font = resolve_font((cfg.section("captions") or {}).get("font"))
    if font:
        print(f"font        {font}")
    else:
        print("font        not found (captions will be skipped)")
    for kind in ("llm", "images", "tts"):
        print(f"{kind:<11} {', '.join(providers.available(kind))}")
    print(f"default     llm={cfg.get('script.provider')} images={cfg.get('images.provider')} "
          f"tts={cfg.get('tts.provider')}")
    print("status      " + ("ok" if ok else "problems found"))
    return 0 if ok else 1


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    """Accept --json/-q after the subcommand as well as before it."""
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="machine readable output")
    parser.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS,
                        help="suppress progress output")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vgt",
        description="Open short-video pipeline: script -> scenes -> images -> voice -> video.",
    )
    parser.add_argument("-c", "--config", help="YAML config file")
    parser.add_argument("--json", action="store_true", help="machine readable output")
    parser.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")

    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="render one script")
    _add_common_flags(run)
    run.add_argument("script", help="script text file, or - for stdin")
    run.add_argument("-n", "--name", help="project name / output slug")
    run.add_argument("-s", "--style", help="style preset name or YAML path")
    run.add_argument("--scenes", type=int, help="number of scenes")
    run.add_argument("--workers", type=int, help="parallel image/tts workers")
    run.add_argument("--fps", type=int)
    run.add_argument("--width", type=int)
    run.add_argument("--height", type=int)
    run.add_argument("--out", help="output directory or .mp4 path")
    run.add_argument("--music", help="background music file")
    run.add_argument("--no-music", action="store_true")
    run.add_argument("--no-captions", action="store_true")
    run.add_argument("--transition", help="scene transition (app or ffmpeg name)")
    run.add_argument("--motion", help="camera motion: " + ", ".join(MOTIONS))
    run.add_argument("--seed", type=int, help="diffusion seed (-1 = random)")
    run.add_argument(
        "--max-duration",
        type=float,
        help="maximum final duration in seconds; narration is gently sped up if needed",
    )
    run.set_defaults(func=cmd_run)

    watch = sub.add_parser("watch", help="watch a folder and render every new script")
    _add_common_flags(watch)
    watch.add_argument("--dir", default="incoming", help="drop folder (default: incoming)")
    watch.add_argument("--pattern", default="*.txt", help="glob for scripts (default: *.txt)")
    watch.add_argument("--interval", type=float, default=15.0, help="poll seconds")
    watch.add_argument("--once", action="store_true", help="process current files and exit")
    watch.add_argument("-s", "--style", help="style preset name or YAML path")
    watch.add_argument("--scenes", type=int)
    watch.add_argument("--workers", type=int)
    watch.add_argument("--fps", type=int)
    watch.add_argument("--width", type=int)
    watch.add_argument("--height", type=int)
    watch.add_argument("--out", help="output directory")
    watch.add_argument("--music")
    watch.add_argument("--no-music", action="store_true")
    watch.add_argument("--no-captions", action="store_true")
    watch.add_argument("--transition")
    watch.add_argument("--motion")
    watch.add_argument("--seed", type=int)
    watch.add_argument("--max-duration", type=float)
    watch.set_defaults(func=cmd_watch)

    lst = sub.add_parser("list", help="list rendered projects")
    _add_common_flags(lst)
    lst.add_argument("--limit", type=int, default=50)
    lst.set_defaults(func=cmd_list)

    styles = sub.add_parser("styles", help="list available style presets")
    _add_common_flags(styles)
    styles.add_argument("--dir")
    styles.set_defaults(func=cmd_styles)

    trans = sub.add_parser("transitions", help="list supported transitions")
    _add_common_flags(trans)
    trans.set_defaults(func=cmd_transitions)

    imp = sub.add_parser("import-style", help="import a style from sdData JSON")
    _add_common_flags(imp)
    imp.add_argument("file", help="JSON file containing an sdData object")
    imp.add_argument("--name", help="override the preset name")
    imp.add_argument("--out", help="directory for the generated YAML")
    imp.set_defaults(func=cmd_import_style)

    exp = sub.add_parser("export-style", help="print a preset as sdData JSON")
    _add_common_flags(exp)
    exp.add_argument("style", help="style name or YAML path")
    exp.add_argument("--out", help="write JSON to this file")
    exp.set_defaults(func=cmd_export_style)

    doctor = sub.add_parser("doctor", help="check the environment")
    _add_common_flags(doctor)
    doctor.set_defaults(func=cmd_doctor)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = Config.load(args.config)
    if args.json:
        cfg.data["json"] = True
    _apply_overrides(cfg, args)
    try:
        return int(args.func(args, cfg))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

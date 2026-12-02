"""Pipeline orchestration: script -> scenes -> images -> voice -> video.

The pipeline is content addressed and resumable: every intermediate file is
keyed by a hash of the inputs that produced it, so re-running the same job
only re-renders what actually changed.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import providers, render
from .config import Config
from .models import Project, Scene, StylePreset, resolve_motion, slugify


def _hash_json(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _retry(fn: Callable[[], Any], attempts: int = 3, delay: float = 1.5):
    last: Optional[Exception] = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # pragma: no cover - provider specific
            last = exc
            if i < attempts - 1:
                time.sleep(delay * (i + 1))
    raise last  # type: ignore[misc]


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        log: Optional[Callable[..., None]] = None,
        progress: Optional[Callable[..., None]] = None,
    ):
        self.cfg = cfg
        self.log = log or (lambda *a, **k: None)
        self.progress = progress or (lambda *a, **k: None)

    # ------------------------------------------------------------------ helpers
    def _emit(self, stage: str, done: int, total: int, message: str = "") -> None:
        try:
            self.progress(stage, done, total, message)
        except Exception:
            pass

    @staticmethod
    def _title_hint(text: str) -> str:
        words = (text.strip().split() or ["video"])[:8]
        return " ".join(words)

    def _pool(self) -> int:
        return max(1, int(self.cfg.get("project.workers", 2) or 1))

    # --------------------------------------------------------------------- run
    def run(
        self,
        script_text: str,
        *,
        name: Optional[str] = None,
        style: Optional[Dict[str, Any]] = None,
        out_path: Optional[str] = None,
    ) -> Project:
        cfg = self.cfg
        script_text = (script_text or "").strip()
        if not script_text:
            raise ValueError("script is empty")

        style_cfg = dict(cfg.section("style") or {})
        style_cfg.update(style or {})
        preset = StylePreset.from_dict(style_cfg)

        slug = slugify(name or self._title_hint(script_text))
        work_root = cfg.path(cfg.get("project.work_dir", ".vgt")) or Path(".vgt")
        work = work_root / slug
        images_dir = work / "images"
        audio_dir = work / "audio"
        clips_dir = work / "clips"
        for directory in (work, images_dir, audio_dir, clips_dir):
            directory.mkdir(parents=True, exist_ok=True)

        project_file = work / "project.json"
        if project_file.exists():
            project = Project.load(str(project_file))
        else:
            project = Project(name=name or slug, slug=slug, source_text=script_text, style=preset)
        project.slug = slug
        project.name = name or project.name or slug
        project.source_text = script_text
        project.style = preset
        project.status = "running"
        hashes = project.meta.setdefault("hashes", {})

        fps = cfg.fps
        width, height = cfg.width, cfg.height
        use_cache = bool(cfg.get("project.cache", True))

        # -- 1. script ---------------------------------------------------------
        self._emit("script", 0, 1, slug)
        script_cfg = cfg.section("script")
        script_hash = _hash_json(
            {
                "script": script_text,
                "scenes": script_cfg.get("scenes"),
                "max_chars": script_cfg.get("max_chars_per_scene"),
                "provider": script_cfg.get("provider"),
                "model": script_cfg.get("model"),
            }
        )
        if use_cache and project.scenes and hashes.get("script") == script_hash:
            self.log("script: cached")
        else:
            llm = providers.get_provider("llm", script_cfg)
            data = _retry(
                lambda: llm.generate(
                    script_text,
                    scenes=int(script_cfg.get("scenes", 4)),
                    max_chars=int(script_cfg.get("max_chars_per_scene", 170)),
                )
            )
            previous = {s.index: s for s in project.scenes}
            project.title = str(data.get("title") or project.title or self._title_hint(script_text))
            rebuilt: List[Scene] = []
            for index, item in enumerate(data.get("scenes") or []):
                scene = Scene(
                    index=index,
                    text=str(item.get("text", "")).strip(),
                    image_prompt=str(item.get("image_prompt", "")).strip(),
                    motion=str(item.get("motion") or ""),
                    transition=str(item.get("transition") or ""),
                    effect=str(item.get("effect") or ""),
                    keyword=str(item.get("keyword") or ""),
                )
                old = previous.get(index)
                if old and old.text == scene.text and old.image_prompt == scene.image_prompt:
                    scene.image_path = old.image_path
                    scene.audio_path = old.audio_path
                    scene.clip_path = old.clip_path
                    scene.duration = old.duration
                if old:
                    scene.motion = old.motion or scene.motion
                    scene.transition = old.transition or scene.transition
                    scene.effect = old.effect or scene.effect
                    scene.keyword = old.keyword or scene.keyword
                rebuilt.append(scene)
            if not rebuilt:
                raise RuntimeError("script stage produced no scenes")
            project.scenes = rebuilt
            hashes["script"] = script_hash
            self.log(f"script: {len(project.scenes)} scenes")
        self._emit("script", 1, 1, f"{len(project.scenes)} scenes")

        # -- 2. images ---------------------------------------------------------
        images_cfg = cfg.section("images")
        image_provider = providers.get_provider("images", images_cfg)
        image_hashes = hashes.setdefault("images", {})

        def make_image(scene: Scene) -> None:
            prompt = preset.image_prompt(scene.image_prompt)
            target = images_dir / f"scene_{scene.index:02d}.png"
            key = _hash_json(
                {"prompt": prompt, "preset": preset.to_dict(), "provider": images_cfg}
            )
            if use_cache and target.exists() and image_hashes.get(str(scene.index)) == key:
                scene.image_path = str(target)
                return
            _retry(lambda: image_provider.generate(prompt, preset, str(target)))
            image_hashes[str(scene.index)] = key
            scene.image_path = str(target)

        self._run_parallel(project.scenes, make_image, "images")

        # -- 3. tts ------------------------------------------------------------
        tts_cfg = cfg.section("tts")
        tts_provider = providers.get_provider("tts", tts_cfg)
        tts_hashes = hashes.setdefault("tts", {})

        def make_audio(scene: Scene) -> None:
            target = audio_dir / f"scene_{scene.index:02d}.wav"
            key = _hash_json({"text": scene.text, "cfg": tts_cfg})
            if use_cache and target.exists() and tts_hashes.get(str(scene.index)) == key:
                scene.audio_path = str(target)
                return
            _retry(lambda: tts_provider.synthesize(scene.text, str(target)))
            tts_hashes[str(scene.index)] = key
            scene.audio_path = str(target)

        self._run_parallel(project.scenes, make_audio, "tts")

        # -- 4. clips ----------------------------------------------------------
        clip_hashes = hashes.setdefault("clips", {})
        total = len(project.scenes)
        for position, scene in enumerate(project.scenes):
            self._emit("clips", position, total, f"scene {scene.index}")
            target = clips_dir / f"scene_{scene.index:02d}.mp4"
            motion = resolve_motion(scene.motion or preset.motion)
            effect = scene.effect
            key = _hash_json(
                {
                    "image": image_hashes.get(str(scene.index)) or scene.image_path,
                    "audio": tts_hashes.get(str(scene.index)) or scene.audio_path,
                    "motion": motion,
                    "motion_strength": preset.camera_motion_strength,
                    "effect": effect,
                    "fps": fps,
                    "size": [width, height],
                    "captions": cfg.section("captions"),
                    "render": cfg.section("render"),
                }
            )
            if use_cache and target.exists() and clip_hashes.get(str(scene.index)) == key:
                scene.clip_path = str(target)
                scene.duration = render.probe_duration(str(target))
                continue
            duration = render.build_clip(
                scene.image_path or "",
                scene.audio_path,
                str(target),
                width=width,
                height=height,
                fps=fps,
                motion=motion,
                motion_strength=preset.camera_motion_strength,
                effect=effect,
                caption=scene.text,
                cfg=cfg.data,
                workdir=str(work),
            )
            clip_hashes[str(scene.index)] = key
            scene.clip_path = str(target)
            scene.duration = duration
        self._emit("clips", total, total, "")

        # -- 5. assemble -------------------------------------------------------
        out_dir = cfg.path(out_path or cfg.get("project.out_dir", "out")) or Path("out")
        if out_dir.suffix == ".mp4":
            final_path = out_dir
            out_dir.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            final_path = out_dir / f"{slug}.mp4"

        clips = [s.clip_path for s in project.scenes]
        durations = [s.duration for s in project.scenes]
        scene_transitions = [s.transition for s in project.scenes]
        music_cfg = cfg.section("music")
        music_path = cfg.path(music_cfg.get("path")) if music_cfg.get("path") else None

        title_cfg = cfg.section("title")
        title_text = str(title_cfg.get("text") or project.title or "").strip()
        title_active = bool(title_cfg.get("enabled", True)) and bool(title_text)

        master = work / "master.mp4"
        final_key = _hash_json(
            {
                "clips": clip_hashes,
                "transitions": cfg.section("transitions"),
                "scene_transitions": scene_transitions,
                "title": {"cfg": title_cfg, "text": title_text},
                "render": cfg.section("render"),
                "music": music_cfg,
                "out": str(final_path),
            }
        )
        if use_cache and final_path.exists() and hashes.get("final") == final_key:
            self.log("assemble: cached")
        else:
            self._emit("assemble", 0, 1, "joining clips")
            render.assemble(
                clips,
                str(master),
                cfg=cfg.data,
                durations=durations,
                transitions=scene_transitions,
            )
            source_video = str(master)
            if title_active:
                self._emit("assemble", 0, 1, "title")
                titled = work / "titled.mp4"
                render.add_title(
                    source_video,
                    str(titled),
                    title_text,
                    width=width,
                    height=height,
                    cfg=cfg.data,
                    duration=render.probe_duration(source_video),
                )
                source_video = str(titled)
            if music_path and Path(music_path).exists():
                self._emit("assemble", 0, 1, "mixing music")
                render.add_music(
                    source_video,
                    str(music_path),
                    str(final_path),
                    volume=float(music_cfg.get("volume", 0.12)),
                    voice_volume=float(music_cfg.get("voice_volume", 1.0)),
                )
            else:
                if final_path.exists():
                    final_path.unlink()
                os.replace(source_video, final_path)
            hashes["final"] = final_key
            self._emit("assemble", 1, 1, str(final_path))

        project.out_path = str(final_path)
        project.status = "done"
        project.save(str(project_file))
        if not bool(cfg.get("project.keep_intermediate", True)):
            for intermediate in (images_dir, audio_dir):
                shutil.rmtree(intermediate, ignore_errors=True)
        self.log(f"video: {final_path}")
        return project

    # ----------------------------------------------------------- parallel stage
    def _run_parallel(self, scenes: List[Scene], fn: Callable[[Scene], None], stage: str) -> None:
        total = len(scenes)
        done = 0
        workers = min(self._pool(), max(1, total))
        if workers == 1:
            for scene in scenes:
                fn(scene)
                done += 1
                self._emit(stage, done, total, f"scene {scene.index}")
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fn, scene): scene for scene in scenes}
            for future in as_completed(futures):
                future.result()
                done += 1
                self._emit(stage, done, total, f"scene {futures[future].index}")

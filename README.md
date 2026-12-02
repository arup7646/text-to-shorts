# videogpt-open

An open-source, headless short-video pipeline: **script → scenes → images →
voice-over → rendered vertical video**, with caching, resumability and a
drop-folder watch mode so it can run unattended from cron or systemd.

It runs with **zero API keys** out of the box. The default providers are
offline stubs: a deterministic script splitter, procedural placeholder art and
synthesised narration. Point the provider blocks at real services (any
OpenAI-compatible LLM, Stable Diffusion WebUI, OpenAI Images, Replicate,
ElevenLabs, Piper or espeak) when you want production output.

```bash
pip install -e .
vgt doctor
vgt run examples/script.txt --style cinematic
# -> out/script.mp4
```

---

## Why

This project reimplements, clean-room, the pipeline shape that powers a class
of commercial "script to short video" apps:

1. an LLM refines the script and splits it into scenes,
2. each scene gets a still image from a diffusion backend using per-style
   parameters (model, LoRA, steps, CFG, seed, negative prompt),
3. each scene's narration is synthesised to audio,
4. stills become Ken-Burns clips with captions and cross-transitions,
5. everything is muxed into a 9:16 MP4 with an optional music bed.

No code, keys, assets, branding or servers from any proprietary app are
included. The bundled styles are original. See [Provenance](#provenance).

## Install

```bash
git clone <your-fork> videogpt-open
cd videogpt-open
python -m pip install -e .            # core: PyYAML only
python -m pip install -e '.[http]'    # + requests, for hosted providers
```

Requirements:

- Python 3.9+
- **ffmpeg** (with `zoompan`, `xfade`, `acrossfade`, `drawtext`). Either install
  it system-wide, set `VGT_FFMPEG=/path/to/ffmpeg`, or `pip install
  imageio-ffmpeg` and one is bundled automatically.
- A font for captions (`fonts-dejavu` on Debian/Ubuntu; auto-detected).
  Set `VGT_FONT` or `captions.font` to override.

Run `vgt doctor` to verify all of the above.

## Quickstart

```bash
# 1. render a script with the offline stubs
vgt run examples/script.txt --name demo

# 2. same script, a style preset
vgt run examples/script.txt --style cinematic --out renders/

# 3. read the script from stdin
cat story.txt | vgt run - --scenes 6 --workers 4

# 4. list what you have rendered
vgt list
```

Output goes to `out/<slug>.mp4` (1080×1920, 30 fps, H.264/AAC). Per-project
state, cached images/audio/clips and the SQLite library live under `.vgt/`.

## How a job flows

```
script text
   │  script provider (LLM or stub)
   ▼
scenes[]  ──► image provider ──► images/scene_00.png ...   (parallel)
   │                                        │
   │  tts provider ──► audio/scene_00.wav ...│              (parallel)
   ▼                                        ▼
Caption + Ken Burns + narration ──► clips/scene_00.mp4 ...
   │  xfade + acrossfade
   ▼
master.mp4 ──► optional music mix ──► out/<slug>.mp4
```

Each stage is content-addressed. Re-running a job reuses any image, audio
clip or final render whose inputs are unchanged, so editing one line of a
script only re-renders the scenes that changed. `project.json` in the work
directory records the hashes and lets an interrupted run resume.

## Configuration

`vgt run` uses built-in defaults unless you pass `-c config.yaml`. See
[`examples/config.yaml`](examples/config.yaml) for the full reference.

```yaml
project:   { out_dir: out, work_dir: .vgt, fps: 30, width: 1080, height: 1920, workers: 2 }
script:    { provider: stub, scenes: 4, max_chars_per_scene: 170 }
images:    { provider: stub }
tts:       { provider: stub, stability: 0.5, similarity_boost: 0.75, volume: 1.0 }
captions:  { enabled: true, size: 54, y: 0.78, max_chars: 34 }
title:     { enabled: true, size: 64, x: 0.5, y: 0.10 }
music:     { path: null, volume: 0.12, voice_volume: 1.0 }
transitions: { type: fade, duration: 0.35 }
render:    { crf: 20, preset: veryfast }
```

### Providers

| Stage | `provider` | Notes |
|-------|------------|-------|
| script | `stub` | deterministic sentence splitter, no network |
| script | `openai` | any OpenAI-compatible `/chat/completions` (OpenAI, vLLM, Ollama, LM Studio…) |
| images | `stub` | procedural PNG art, no dependencies |
| images | `sdwebui` | Automatic1111 / Forge / SD.Next `/sdapi/v1/txt2img` |
| images | `openai` | `gpt-image-1` / `dall-e-3` |
| images | `replicate` | any Replicate model version that takes prompt/width/height |
| tts | `stub` | synthesised babble with realistic timing |
| tts | `elevenlabs` | `xi-api-key` streaming endpoint |
| tts | `piper` | local neural TTS (`piper --model voice.onnx`) |
| tts | `espeak` | `espeak-ng -w`, fast and tiny |

API keys are read from environment variables named by `*_api_key_env`; they
are never written to the work directory or the library.

Example: local Stable Diffusion + OpenAI script + ElevenLabs voice:

```yaml
script:  { provider: openai, model: gpt-4o-mini }
images:  { provider: sdwebui, base_url: http://127.0.0.1:7860 }
tts:     { provider: elevenlabs, voice: 21m00Tcm4TlvDq8ikWAM }
```

```bash
export OPENAI_API_KEY=...  ELEVENLABS_API_KEY=...
vgt run story.txt --style cinematic --workers 3
```

### Styles

A style is a YAML file with the diffusion and motion parameters applied to
every scene:

```yaml
name: cinematic
prompt: cinematic film still, anamorphic 35mm, volumetric light, rich color grading
negative_prompt: text, watermark, logo, blurry, cartoon
model: sd_xl_base_1.0
lora:
  - { name: film_grain, weight: 0.6 }
steps: 32
cfg_scale: 6.5
seed: -1
width: 1024
height: 1536
ken_burns: true
camera_motion: zoom_in   # zoom_in | zoom_out | pan_left | pan_right | pan_up | pan_down | none
camera_motion_strength: 1.0
```

`vgt run story.txt --style cinematic` resolves the name against `styles/`,
then `examples/styles/`. Pass a path to use a file anywhere. `vgt styles`
lists what is available.

The same preset also round-trips through the camelCase `sdData` object used by
the hosted app, so exported presets can be imported without hand-editing:

```bash
vgt run story.txt --style cinematic --motion pan_left --seed 42 --transition WipeLeft
vgt transitions            # app catalogue names + ffmpeg xfade names
vgt export-style cinematic --out cine.json    # sdData JSON
vgt import-style cine.json --out styles       # back to YAML
```

Transition names are normalised, so `WipeLeft`, `wipe_left`, `wipeleft` and
`ZoomInBottomLeft` all resolve; unknown names fall back to `fade`.

## Automation

### Drop-folder watch mode

```bash
vgt watch --dir incoming --pattern '*.txt' --style documentary --interval 10
```

Drop a `.txt` script into `incoming/`; the job renders to `out/<name>.mp4`, the
source file moves to `incoming/done/`, and failures move to `incoming/failed/`
with an `.error.txt`. The watcher keeps going after a bad script. `--once`
processes the current backlog and exits (useful from cron).

### cron

```cron
*/5 * * * *  cd /srv/videogpt-open && .venv/bin/vgt watch --once --dir incoming >> var/watch.log 2>&1
```

### systemd

```ini
# /etc/systemd/system/videogpt-watch.service
[Unit]
Description=videogpt-open watch queue
After=network-online.target

[Service]
WorkingDirectory=/srv/videogpt-open
Environment=OPENAI_API_KEY=... ELEVENLABS_API_KEY=...
ExecStart=/srv/videogpt-open/.venv/bin/vgt watch --dir incoming
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
systemctl enable --now videogpt-watch
```

### Batch from a script

```bash
for f in scripts/*.txt; do
  vgt run "$f" --style cinematic --json --quiet >> renders.jsonl
done
```

`--json` prints a single object (`slug`, `title`, `out_path`, `scenes`) and
suppresses progress, so it composes with `jq`.

## Docker

```bash
docker build -t videogpt-open .
docker run --rm -v "$PWD:/work" -w /work \
  -e OPENAI_API_KEY -e ELEVENLABS_API_KEY \
  videogpt-open run story.txt --style cinematic
```

The image bundles ffmpeg and DejaVu fonts, so it works with no host setup.

## Library

Rendered jobs are recorded in `.vgt/library.sqlite3` (slug, status, style,
scene count, output path, timestamps). Query it directly or with `vgt list`.
Delete the `.vgt` directory to start clean; nothing else is stored.

## Development

```bash
python -m pip install -e '.[dev,http]'
pytest -q
```

The test suite renders a small real MP4 with the stub providers and asserts on
the output container, so it validates the whole pipeline without network
access.

### Layout

```
vgt/
  cli.py            run / watch / list / styles / transitions / import-export / doctor
  config.py         defaults + YAML merge
  models.py         StylePreset, Scene, Project
  pipeline.py       staged orchestration, caching, resume
  render.py         Ken Burns, captions, xfade/acrossfade, music
  ffmpeg_tools.py   binary discovery, probing, subprocess
  png.py            zero-dependency PNG writer / placeholder art
  library.py        sqlite project table
  providers/
    base.py         registry
    llm.py          stub + OpenAI-compatible
    images.py       stub + sdwebui + openai + replicate
    tts.py          stub + elevenlabs + piper + espeak
examples/
  config.yaml, script.txt, styles/*.yaml
```

Adding a provider is two lines in the relevant module:

```python
class MyImages(BaseImageProvider):
    name = "mybackend"
    def generate(self, prompt, preset, out_path): ...

register("images", "mybackend", MyImages)
```

## Troubleshooting

- **`ffmpeg not found`** — install it, set `VGT_FFMPEG`, or `pip install
  imageio-ffmpeg`.
- **No captions** — no font was found. Install `fonts-dejavu` or set
  `captions.font`.
- **`unknown ... provider`** — check the spelling against `vgt doctor`; it
  lists every registered provider per stage.
- **Slow first render** — it encodes every clip and the master; later runs hit
  the cache.
- **Re-render one project from scratch** — delete its directory under
  `.vgt/<slug>/`.

## Provenance

This is an independent clean-room implementation. It was written from a
description of a general pipeline architecture (LLM scene splitting, diffusion
stills, TTS, Ken-Burns assembly). It contains no decompiled code, no API keys,
no branding, no proprietary assets and talks to no vendor servers other than
the ones you explicitly configure. Style presets and prompts here are
original.

## License

MIT — see [LICENSE](LICENSE).

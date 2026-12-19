<p align="center">
  <img src="docs/logo.svg" width="420" alt="text to shorts">
</p>

<p align="center">
  <a href="https://github.com/arup7646/text-to-shorts/actions/workflows/ci.yml"><img alt="ci" src="https://img.shields.io/github/actions/workflow/status/arup7646/text-to-shorts/ci.yml?style=flat-square"></a>
  <img alt="python" src="https://img.shields.io/badge/python-3.9%2B-3776AB?style=flat-square">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-22c55e?style=flat-square">
  <img alt="ffmpeg" src="https://img.shields.io/badge/ffmpeg-zoompan%20%7C%20xfade-007808?style=flat-square">
  <img alt="no API keys" src="https://img.shields.io/badge/API%20keys-none%20required-22d3ee?style=flat-square">
</p>

<h3 align="center">Turn a paragraph into a captioned vertical video.</h3>

<p align="center">
  Script → scenes → images → voice → <strong>9:16 MP4</strong>.<br>
  Offline stubs by default. Plug in any LLM, diffusion backend, or TTS when you want production output.
</p>

![text to shorts running in a terminal, next to a rendered 9:16 frame](docs/preview-desktop.png)

## What it does

- **One command, real output.** `vgt run story.txt` writes a 1080×1920 H.264/AAC
  MP4 with narration, burned-in captions, Ken Burns motion and transitions.
- **Works offline out of the box.** A deterministic script splitter, procedural
  stills and synthesised narration mean no accounts, keys or network on the
  first run.
- **Bring your own backends.** OpenAI-compatible chat, Stable Diffusion WebUI,
  OpenAI Images, NVIDIA NIM, Replicate, ElevenLabs, Piper and espeak are all
  one config block away.
- **Built to automate.** A drop-folder watch mode, a daily GitHub Actions
  cartoon pipeline, `--json` output, a SQLite library and content-addressed
  caching make it safe to run from cron or systemd.
- **Shorts-safe pacing.** `--max-duration` / `project.max_duration` fits the
  final MP4 under a hard limit by gently speeding narration up when needed —
  never by cutting a sentence.
- **Portable presets.** Styles round-trip as YAML or as the camelCase `sdData`
  JSON used by hosted generators, and the full transition catalogue is mapped
  to ffmpeg.

## Quickstart

```bash
gh repo clone arup7646/text-to-shorts
cd text-to-shorts
python -m pip install -e .
vgt doctor
vgt run examples/script.txt --style cinematic
# -> out/script.mp4
```

Output goes to `out/<slug>.mp4` (1080×1920, 30 fps). Per-project state, cached
images/audio/clips and the SQLite library live under `.vgt/`.

<p align="center">
  <img src="docs/preview-mobile.png" width="100%" alt="three scenes from a rendered short: captions, Ken Burns and transitions">
</p>

## Install

![install, check and render in three steps](docs/preview-install.png)

```bash
git clone https://github.com/arup7646/text-to-shorts
cd text-to-shorts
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
project:   { out_dir: out, work_dir: .vgt, fps: 30, width: 1080, height: 1920,
             workers: 2, max_duration: null, max_audio_speed: 2.0 }
script:    { provider: stub, scenes: 4, max_chars_per_scene: 170 }
images:    { provider: stub }
tts:       { provider: stub, stability: 0.5, similarity_boost: 0.75, volume: 1.0 }
captions:  { enabled: true, size: 54, y: 0.78, max_chars: 34 }
title:     { enabled: true, size: 64, x: 0.5, y: 0.10 }
music:     { path: null, volume: 0.12, voice_volume: 1.0 }
transitions: { type: fade, duration: 0.35 }
render:    { crf: 20, preset: veryfast, scene_padding: 0.35, min_scene_duration: 1.2 }
```

`project.max_duration` caps the final MP4 (for example `59.5` for a YouTube
Short). If the narration would overshoot, the pipeline applies a small
`atempo` speed-up to every narration track — complete sentences are preserved,
never trimmed mid-sentence — and fails clearly if the script is too long even
at `max_audio_speed`.

### Providers

| Stage | `provider` | Notes |
|-------|------------|-------|
| script | `stub` | deterministic sentence splitter, no network |
| script | `openai` | any OpenAI-compatible `/chat/completions` (OpenAI, vLLM, Ollama, LM Studio…) |
| images | `stub` | procedural PNG art, no dependencies |
| images | `sdwebui` | Automatic1111 / Forge / SD.Next `/sdapi/v1/txt2img` |
| images | `openai` | `gpt-image-1` / `dall-e-3` |
| images | `nvidia` | NVIDIA NIM hosted FLUX Klein (`POST /v1/genai/<model>`) |
| images | `pollinations` | Pollinations: `gen.pollinations.ai` with `POLLINATIONS_API_KEY` (no per-IP limit, no wordmark, any model) or keyless classic `image.pollinations.ai` (`sana`, 1 image/45 s per IP, wordmark trimmed) |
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
lists what is available; the bundled presets are `anime`, `cartoon`,
`cinematic` and `documentary`.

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

### Daily 60-second cartoon short (GitHub Actions)

[`scripts/daily_short.py`](scripts/daily_short.py) is a complete daily
producer built on top of `vgt run`:

1. picks a fresh funny cartoon premise from a curated bank of 200+ premises
   while avoiding anything recorded in `.github/state/topics.json` within the
   last `--repeat-after-days` (default 180),
2. writes a 120–150 word narration with an OpenAI-compatible chat model when
   `OPENAI_API_KEY` or `NVIDIA_API_KEY` is available, or a deterministic
   offline template otherwise,
3. renders it with the `cartoon` style (`vgt/styles/cartoon.yaml`) and the
   `59.5s` duration budget from `config/daily.yaml`,
4. writes `out/<slug>.mp4`, `out/<slug>.json`, and `out/latest.json` (the
   sidecar metadata is the contract for a future `upload_youtube.py`),
5. records the successful topic in `.github/state/topics.json`.

Providers are selected automatically from what is available:

| Secret / tool | Effect |
|---|---|
| `OPENAI_API_KEY` | LLM script + `images.provider: openai` (`gpt-image-1`) |
| `NVIDIA_API_KEY` | NVIDIA NIM script (`qwen/qwen4-35b-a3b`) + images (`black-forest-labs/flux.2-klein-4b`) when OpenAI is absent; rejected/blocked scenes fall back to Pollinations |
| `POLLINATIONS_API_KEY` | Pollinations image generation (also used as the NVIDIA image fallback): `gen.pollinations.ai` with no per-IP limit, no wordmark and selectable model (`POLLINATIONS_IMAGE_MODEL`, default `flux`); optional but strongly recommended for scheduled runs because the keyless classic endpoint is limited per IP and CI runners share IPs |
| `ELEVENLABS_API_KEY` | `tts.provider: elevenlabs` |
| `REPLICATE_API_TOKEN` + `REPLICATE_VERSION` | Replicate images when OpenAI/NVIDIA are absent |
| `espeak-ng` on PATH | free local narration fallback |
| nothing | full offline stub render (perfect for dry runs) |

Optional repository variables override provider models/endpoints:
`OPENAI_BASE_URL`, `OPENAI_SCRIPT_MODEL`, `OPENAI_IMAGE_MODEL`,
`NVIDIA_SCRIPT_BASE_URL`, `NVIDIA_SCRIPT_MODEL`, `NVIDIA_IMAGE_BASE_URL`,
`NVIDIA_IMAGE_MODEL`, `NVIDIA_IMAGE_FALLBACK` (`pollinations` by default,
`none` to disable), `POLLINATIONS_IMAGE_MODEL`, `REPLICATE_VERSION`,
`ELEVENLABS_VOICE_ID`.

[`.github/workflows/daily-short.yml`](.github/workflows/daily-short.yml) runs
daily at 14:17 UTC and supports manual dispatch with optional `topic`, `style`
and `dry_run` inputs. It installs ffmpeg, fonts and espeak, runs `vgt doctor`
and `pytest`, renders, uploads the MP4 + JSON as an artifact, then commits the
updated topic state back to the default branch. To use the real providers, add
the secrets under **Settings → Secrets and variables → Actions**; keys are
only injected via environment variables and never written to files or logs.

```bash
# same flow locally, offline, without touching the committed state
python -m scripts.daily_short --llm offline --dry-run \
  --topic "a penguin who tries to sell ice to a snowman" \
  --state-file /tmp/topics.json
```

The YouTube upload step is intentionally not enabled yet. Once
`scripts/upload_youtube.py` is added, point it at `out/latest.json` and
uncomment the final step in the workflow (gated by the
`YOUTUBE_UPLOAD_ENABLED` repository variable).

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
*/5 * * * *  cd /srv/text-to-shorts && .venv/bin/vgt watch --once --dir incoming >> var/watch.log 2>&1
```

### systemd

```ini
# /etc/systemd/system/text-to-shorts-watch.service
[Unit]
Description=text-to-shorts watch queue
After=network-online.target

[Service]
WorkingDirectory=/srv/text-to-shorts
Environment=OPENAI_API_KEY=... ELEVENLABS_API_KEY=...
ExecStart=/srv/text-to-shorts/.venv/bin/vgt watch --dir incoming
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
systemctl enable --now text-to-shorts-watch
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
docker build -t text-to-shorts .
docker run --rm -v "$PWD:/work" -w /work \
  -e OPENAI_API_KEY -e ELEVENLABS_API_KEY \
  text-to-shorts run story.txt --style cinematic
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

The README previews are generated from real render frames (no mockups):

```bash
python -m pip install -e '.[docs]'
python docs/make_previews.py
```

### Layout

```
vgt/
  cli.py            run / watch / list / styles / transitions / import-export / doctor
  config.py         defaults + YAML merge
  models.py         StylePreset, Scene, Project
  pipeline.py       staged orchestration, caching, resume, duration budget
  render.py         Ken Burns, captions, xfade/acrossfade, tempo fit, music
  ffmpeg_tools.py   binary discovery, probing, subprocess
  png.py            zero-dependency PNG writer / placeholder art
  library.py        sqlite project table
  providers/
    base.py         registry
    llm.py          stub + OpenAI-compatible
    images.py       stub + sdwebui + openai + nvidia + pollinations + replicate
    tts.py          stub + elevenlabs + piper + espeak
  styles/           anime, cartoon, cinematic, documentary
scripts/
  daily_short.py    daily topic -> script -> vgt render -> metadata + state
  topics.py         curated funny cartoon topic bank
config/
  daily.yaml        automation defaults (cartoon, 59.5s cap)
examples/
  config.yaml, script.txt, styles/*.yaml
docs/
  logo.svg, preview-*.png, frames/, make_previews.py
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

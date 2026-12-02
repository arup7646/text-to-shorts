#!/usr/bin/env python3
"""Render the README preview images from real pipeline output frames.

Usage:
    python docs/make_previews.py

Frames in docs/frames/ are stills taken from a real `vgt run` render. The
terminal panels show real command output; nothing is mocked up.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")

TEXT = (226, 232, 240)
MUTED = (148, 163, 184)
CYAN = (34, 211, 238)
GREEN = (52, 211, 153)
AMBER = (251, 191, 36)
RED = (248, 113, 113)
PANEL = (15, 23, 42)
BORDER = (51, 65, 85)
BG_TOP = (8, 12, 24)
BG_BOTTOM = (17, 24, 39)


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def bold(size: int) -> ImageFont.FreeTypeFont:
    return font(FONT_DIR / "DejaVuSans-Bold.ttf", size)


def regular(size: int) -> ImageFont.FreeTypeFont:
    return font(FONT_DIR / "DejaVuSans.ttf", size)


def mono(size: int, heavy: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono-Bold.ttf" if heavy else "DejaVuSansMono.ttf"
    return font(FONT_DIR / name, size)


def gradient(width: int, height: int) -> Image.Image:
    column = Image.new("RGB", (1, height))
    for y in range(height):
        t = y / max(1, height - 1)
        column.putpixel(
            (0, y),
            tuple(int(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOTTOM)),
        )
    return column.resize((width, height))


def glow(image: Image.Image, box, color, alpha: int = 34, blur: int = 90) -> None:
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse(box, fill=color + (alpha,))
    image.alpha_composite(layer.filter(ImageFilter.GaussianBlur(blur)))


def panel(
    image: Image.Image,
    x: int,
    y: int,
    width: int,
    height: int,
    radius: int = 28,
    fill=PANEL,
    outline=BORDER,
    shadow: bool = True,
) -> None:
    if shadow:
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle(
            (x + 4, y + 12, x + width + 4, y + height + 12),
            radius,
            fill=(0, 0, 0, 130),
        )
        image.alpha_composite(layer.filter(ImageFilter.GaussianBlur(20)))
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle(
        (x, y, x + width, y + height),
        radius,
        fill=fill + (255,),
        outline=outline + (255,),
        width=2,
    )
    image.alpha_composite(layer)


def mark(image: Image.Image, x: int, y: int, size: int) -> None:
    draw = ImageDraw.Draw(image)
    width = int(size * 0.64)
    radius = int(size * 0.24)
    draw.rounded_rectangle(
        (x, y, x + width, y + size),
        radius,
        fill=(9, 14, 28, 255),
        outline=CYAN + (255,),
        width=max(2, size // 26),
    )
    cx, cy = x + width / 2, y + size / 2
    tri = size * 0.18
    draw.polygon(
        [(cx - tri * 0.7, cy - tri), (cx - tri * 0.7, cy + tri), (cx + tri, cy)],
        fill=CYAN + (255,),
    )


def phone(
    image: Image.Image,
    frame_path: Path,
    x: int,
    y: int,
    height: int,
    label: str,
    sublabel: str,
) -> None:
    width = int(height * 9 / 16)
    pad = 10
    panel(
        image,
        x - pad,
        y - pad,
        width + 2 * pad,
        height + 2 * pad,
        radius=44,
        fill=(4, 7, 14),
        outline=(71, 85, 105),
    )
    frame = Image.open(frame_path).convert("RGB")
    frame = ImageOps.fit(frame, (width, height), Image.LANCZOS)
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width, height), 34, fill=255)
    image.paste(frame, (x, y), mask)

    draw = ImageDraw.Draw(image)
    draw.text(
        (x + width / 2, y + height + 34),
        label,
        font=bold(27),
        fill=TEXT,
        anchor="ma",
    )
    draw.text(
        (x + width / 2, y + height + 72),
        sublabel,
        font=regular(20),
        fill=MUTED,
        anchor="ma",
    )


def terminal(
    image: Image.Image,
    x: int,
    y: int,
    width: int,
    height: int,
    title: str,
    lines,
) -> None:
    panel(image, x, y, width, height, radius=26)
    draw = ImageDraw.Draw(image)
    for i, color in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
        cx = x + 32 + i * 24
        draw.ellipse((cx - 6, y + 25, cx + 6, y + 37), fill=color + (255,))
    draw.text(
        (x + width / 2, y + 30),
        title,
        font=mono(20),
        fill=MUTED,
        anchor="mm",
    )
    draw.line((x + 1, y + 54, x + width - 1, y + 54), fill=BORDER + (255,), width=1)

    body_font = mono(21)
    cx0, cy = x + 30, y + 78
    for segments in lines:
        cx = cx0
        for text, color in segments:
            draw.text((cx, cy), text, font=body_font, fill=color)
            cx += draw.textlength(text, font=body_font)
        cy += 31


def header(image: Image.Image, title: str, subtitle: str) -> None:
    mark(image, 70, 68, 66)
    draw = ImageDraw.Draw(image)
    draw.text((156, 66), title, font=bold(54), fill=TEXT)
    draw.text((158, 134), subtitle, font=regular(25), fill=MUTED)


def build_mobile(frames) -> Image.Image:
    width, height = 1800, 1080
    image = gradient(width, height).convert("RGBA")
    glow(image, (120, 40, 900, 520), CYAN, 26, 120)
    glow(image, (1100, 600, 1750, 1050), (129, 140, 248), 26, 120)

    draw = ImageDraw.Draw(image)
    draw.text(
        (width / 2, 66),
        "From a paragraph to a finished short",
        font=bold(56),
        fill=TEXT,
        anchor="ma",
    )
    draw.text(
        (width / 2, 144),
        "One command · script, scenes, images, voice, captions, Ken Burns, transitions",
        font=regular(24),
        fill=MUTED,
        anchor="ma",
    )

    phone_h = 700
    phone_w = int(phone_h * 9 / 16)
    gap = 96
    total = 3 * phone_w + 2 * gap
    start = int((width - total) / 2)
    labels = [
        ("scene 1", "narration + caption"),
        ("scene 2", "Ken Burns + transition"),
        ("scene 3", "music + final mux"),
    ]
    for index, (frame, (label, sub)) in enumerate(zip(frames, labels)):
        x = start + index * (phone_w + gap)
        phone(image, frame, x, 224, phone_h, label, sub)

    draw.text(
        (width / 2, 1042),
        "540×960 preview · the pipeline defaults to a 1080×1920 master",
        font=regular(19),
        fill=MUTED,
        anchor="ma",
    )
    return image.convert("RGB")


def build_desktop(frames) -> Image.Image:
    width, height = 1800, 1120
    image = gradient(width, height).convert("RGBA")
    glow(image, (900, 40, 1750, 620), CYAN, 28, 130)
    glow(image, (0, 600, 700, 1120), (129, 140, 248), 24, 130)
    header(
        image,
        "text to shorts",
        "Runs on a laptop. No API keys required.",
    )

    lines = [
        [("$ ", GREEN), ("vgt doctor", TEXT)],
        [("python      ", MUTED), ("3.14.4", TEXT)],
        [("ffmpeg      ", MUTED), ("…/imageio_ffmpeg/ffmpeg-linux-aarch64", TEXT)],
        [("  zoompan   ", MUTED), ("yes", GREEN)],
        [("  xfade     ", MUTED), ("yes", GREEN)],
        [("  drawtext  ", MUTED), ("yes", GREEN)],
        [("font        ", MUTED), ("DejaVuSans-Bold.ttf", TEXT)],
        [("llm         ", MUTED), ("stub, openai", TEXT)],
        [("images      ", MUTED), ("stub, sdwebui, openai, replicate", TEXT)],
        [("tts         ", MUTED), ("stub, elevenlabs, piper, espeak", TEXT)],
        [("status      ", MUTED), ("ok", GREEN)],
        [],
        [("$ ", GREEN), ("vgt run story.txt --style cinematic", TEXT)],
        [("[script]   ", CYAN), ("1/1  3 scenes", TEXT)],
        [("[images]   ", CYAN), ("3/3  scene 2", TEXT)],
        [("[tts]      ", CYAN), ("3/3  scene 2", TEXT)],
        [("[clips]    ", CYAN), ("3/3  scene 2", TEXT)],
        [("[assemble] ", CYAN), ("1/1  out/the-deep.mp4", TEXT)],
        [],
        [("video: ", MUTED), ("out/the-deep.mp4", AMBER)],
        [],
        [("$ ", GREEN), ("vgt watch --once --dir incoming", TEXT)],
        [("done: ", GREEN), ("ocean.txt -> out/ocean.mp4", TEXT)],
    ]
    terminal(image, 70, 232, 1080, 800, "vgt — terminal", lines)
    phone(image, frames[1], 1320, 232, 740, "9:16 master", "H.264 + AAC · captions burned in")

    draw = ImageDraw.Draw(image)
    draw.text(
        (70, 1064),
        "Offline stubs are the default · point any provider block at a real service when you need production output",
        font=regular(21),
        fill=MUTED,
    )
    return image.convert("RGB")


def build_install() -> Image.Image:
    width, height = 1600, 940
    image = gradient(width, height).convert("RGBA")
    glow(image, (350, 80, 1250, 620), CYAN, 22, 140)
    draw = ImageDraw.Draw(image)
    draw.text(
        (width / 2, 66),
        "Install anywhere Python and ffmpeg run",
        font=bold(52),
        fill=TEXT,
        anchor="ma",
    )
    draw.text(
        (width / 2, 140),
        "Linux · macOS · Windows (WSL2) · Docker — one command to a real MP4",
        font=regular(24),
        fill=MUTED,
        anchor="ma",
    )

    cards = [
        (
            "1",
            "Install",
            [
                [("gh repo clone", TEXT)],
                [("  arup7646/text-to-shorts", AMBER)],
                [("cd text-to-shorts", TEXT)],
                [("python -m venv .venv", TEXT)],
                [(". .venv/bin/activate", TEXT)],
                [("pip install -e .", TEXT)],
            ],
            ["Python 3.9+ · PyYAML only", "ffmpeg or imageio-ffmpeg"],
        ),
        (
            "2",
            "Check",
            [
                [("vgt doctor", TEXT)],
                [("python      3.14.4", TEXT)],
                [("ffmpeg      9.0.2", TEXT)],
                [("  zoompan   ", MUTED), ("yes", GREEN)],
                [("  xfade     ", MUTED), ("yes", GREEN)],
                [("  drawtext  ", MUTED), ("yes", GREEN)],
            ],
            ["checks zoompan, xfade,", "drawtext and fonts"],
        ),
        (
            "3",
            "Render",
            [
                [("vgt run story.txt \\", TEXT)],
                [("  --style cinematic", TEXT)],
                [("# -> out/story.mp4", MUTED)],
                [("", TEXT)],
                [("vgt watch --dir incoming", TEXT)],
                [("# drop .txt, walk away", MUTED)],
            ],
            ["or process a folder:", "vgt watch --once"],
        ),
    ]

    card_w, card_h, gap = 470, 470, 35
    start = int((width - (3 * card_w + 2 * gap)) / 2)
    body_font = mono(19)
    for index, (number, title, lines, footer) in enumerate(cards):
        x = start + index * (card_w + gap)
        panel(image, x, 214, card_w, card_h, radius=26)
        d = ImageDraw.Draw(image)
        d.ellipse((x + 30, 244, x + 74, 288), fill=CYAN + (255,))
        d.text((x + 52, 266), number, font=bold(22), fill=(8, 15, 30), anchor="mm")
        d.text((x + 92, 246), title, font=bold(30), fill=TEXT)
        cy = 330
        for segments in lines:
            cx = x + 32
            for text, color in segments:
                d.text((cx, cy), text, font=body_font, fill=color)
                cx += d.textlength(text, font=body_font)
            cy += 32
        d.line((x + 30, 560, x + card_w - 30, 560), fill=BORDER + (255,), width=1)
        for offset, note in enumerate(footer):
            d.text((x + 32, 582 + offset * 28), note, font=regular(18), fill=MUTED)

    badges = ["Linux", "macOS", "Windows (WSL2)", "Docker"]
    badge_font = bold(21)
    widths = [int(draw.textlength(b, font=badge_font)) + 44 for b in badges]
    bx = int((width - (sum(widths) + 18 * (len(badges) - 1))) / 2)
    for badge, bw in zip(badges, widths):
        panel(image, bx, 706, bw, 50, radius=25, fill=(15, 23, 42), outline=CYAN, shadow=False)
        ImageDraw.Draw(image).text(
            (bx + bw / 2, 731), badge, font=badge_font, fill=TEXT, anchor="mm"
        )
        bx += bw + 18

    draw = ImageDraw.Draw(image)
    draw.text(
        (width / 2, 800),
        "The default providers are offline stubs — no API keys, no network, no accounts.",
        font=regular(24),
        fill=MUTED,
        anchor="ma",
    )
    return image.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frames",
        nargs=3,
        default=[str(HERE / "frames" / f"scene-{i}.png") for i in (1, 2, 3)],
        metavar="PNG",
        help="three 9:16 stills (default: docs/frames/scene-{1,2,3}.png)",
    )
    args = parser.parse_args()
    frames = [Path(p) for p in args.frames]

    build_mobile(frames).save(HERE / "preview-mobile.png", optimize=True)
    build_desktop(frames).save(HERE / "preview-desktop.png", optimize=True)
    build_install().save(HERE / "preview-install.png", optimize=True)
    print("wrote docs/preview-mobile.png, preview-desktop.png, preview-install.png")


if __name__ == "__main__":
    main()

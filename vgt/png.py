"""Zero-dependency PNG writer and procedural placeholder art.

Used by the stub image provider so a fresh checkout renders a real video with
no third-party packages installed. The art is deterministic: the same prompt
always produces the same image, which keeps the pipeline cache stable.
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib
from typing import Sequence, Tuple

Color = Tuple[int, int, int]


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def write_png(path: str, width: int, height: int, pixels: bytearray) -> None:
    """Write a packed RGB bytearray (w*h*3) as an 8-bit RGB PNG."""
    stride = width * 3
    if len(pixels) != stride * height:
        raise ValueError("pixel buffer does not match width*height*3")
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type: none
        raw.extend(pixels[y * stride:(y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n")
        fh.write(_chunk(b"IHDR", ihdr))
        fh.write(_chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
        fh.write(_chunk(b"IEND", b""))


def hsv_to_rgb(h: float, s: float, v: float) -> Color:
    h = h % 1.0
    i = int(h * 6.0) % 6
    f = h * 6.0 - int(h * 6.0)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    r, g, b = [
        (v, t, p),
        (q, v, p),
        (p, v, t),
        (p, q, v),
        (t, p, v),
        (v, p, q),
    ][i]
    return int(r * 255), int(g * 255), int(b * 255)


class Canvas:
    """Tiny RGB rasterizer: vertical gradients, discs and soft bands."""

    def __init__(self, width: int, height: int, top: Color, bottom: Color):
        self.w = width
        self.h = height
        self.px = bytearray(width * height * 3)
        for y in range(height):
            f = y / max(1, height - 1)
            color = (
                int(top[0] + (bottom[0] - top[0]) * f),
                int(top[1] + (bottom[1] - top[1]) * f),
                int(top[2] + (bottom[2] - top[2]) * f),
            )
            row = bytes(color) * width
            self.px[y * width * 3:(y + 1) * width * 3] = row

    def blend(self, x: int, y: int, color: Color, alpha: float) -> None:
        if x < 0 or y < 0 or x >= self.w or y >= self.h:
            return
        i = (y * self.w + x) * 3
        keep = 1.0 - alpha
        px = self.px
        px[i] = int(px[i] * keep + color[0] * alpha)
        px[i + 1] = int(px[i + 1] * keep + color[1] * alpha)
        px[i + 2] = int(px[i + 2] * keep + color[2] * alpha)

    def disc(self, cx: float, cy: float, radius: float, color: Color, alpha: float) -> None:
        r = max(1.0, radius)
        y0 = max(0, int(cy - r))
        y1 = min(self.h - 1, int(cy + r))
        for y in range(y0, y1 + 1):
            dy = y - cy
            inner = r * r - dy * dy
            if inner <= 0:
                continue
            dx = math.sqrt(inner)
            span = max(1, int(2 * dx))
            x0 = int(cx - dx)
            for k in range(span):
                # fade toward the rim so the disc reads as a soft light source
                edge = 1.0 - (k / span * 2 - 1) ** 2 * 0.7
                self.blend(x0 + k, y, color, alpha * edge)

    def band(self, y0: int, y1: int, color: Color, alpha: float) -> None:
        for y in range(max(0, y0), min(self.h, y1 + 1)):
            row_start = y * self.w * 3
            px = self.px
            for x in range(self.w):
                i = row_start + x * 3
                px[i] = int(px[i] * (1 - alpha) + color[0] * alpha)
                px[i + 1] = int(px[i + 1] * (1 - alpha) + color[1] * alpha)
                px[i + 2] = int(px[i + 2] * (1 - alpha) + color[2] * alpha)

    def mountain(
        self, cx: float, base_y: float, half_width: float, peak_height: float,
        color: Color, alpha: float,
    ) -> None:
        """Triangular silhouette rising from *base_y* to *base_y - peak_height*."""
        peak_y = base_y - max(1.0, peak_height)
        for y in range(max(0, int(peak_y)), min(self.h, int(base_y) + 1)):
            f = (y - peak_y) / max(1.0, base_y - peak_y)  # 0 at peak, 1 at base
            span = half_width * f
            x0 = int(cx - span)
            x1 = int(cx + span)
            for x in range(max(0, x0), min(self.w, x1 + 1)):
                self.blend(x, y, color, alpha)

    def save(self, path: str) -> None:
        write_png(path, self.w, self.h, self.px)


def _seed_of(text: str, seed: int | None) -> float:
    h = hashlib.sha256(f"{seed}|{text}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def render_stub_image(
    prompt: str,
    width: int,
    height: int,
    seed: int | None = None,
) -> Canvas:
    """Paint an abstract, deterministic image for *prompt*."""
    r = _seed_of(prompt, seed)
    hue = r
    warm = hsv_to_rgb((hue + 0.08) % 1.0, 0.55, 0.85)
    cool = hsv_to_rgb((hue + 0.55) % 1.0, 0.65, 0.55)
    sky_top = hsv_to_rgb(hue, 0.55, 0.20 + 0.15 * r)
    sky_bottom = hsv_to_rgb((hue + 0.12) % 1.0, 0.45, 0.55 + 0.2 * r)

    canvas = Canvas(width, height, sky_top, sky_bottom)
    horizon = int(height * (0.52 + 0.18 * (r - 0.5)))

    # distant light source, then the far shore
    canvas.disc(width * (0.25 + 0.5 * r), horizon * (0.45 + 0.2 * r), width * 0.30, warm, 0.60)
    canvas.band(horizon, height - 1, hsv_to_rgb((hue + 0.5) % 1.0, 0.7, 0.12), 0.55)

    # layered ridges, darkest at the front
    ridge = hsv_to_rgb((hue + 0.5) % 1.0, 0.75, 0.10)
    canvas.mountain(width * (0.15 + 0.3 * r), horizon + height * 0.14,
                    width * 0.55, height * 0.20, ridge, 0.45)
    canvas.mountain(width * (0.55 + 0.35 * r), horizon + height * 0.26,
                    width * 0.62, height * 0.24, ridge, 0.65)
    canvas.mountain(width * (0.80 - 0.4 * r), horizon + height * 0.34,
                    width * 0.40, height * 0.13, ridge, 0.75)

    # soft foreground mass + a couple of light blooms
    canvas.disc(width * (0.15 + 0.7 * r), height * (0.88 + 0.05 * r), width * 0.45, cool, 0.22)
    canvas.disc(width * (0.85 - 0.5 * r), height * (0.30 + 0.1 * r), width * 0.20, warm, 0.16)

    for i in range(2):
        rr = _seed_of(prompt, (seed or 0) + i + 1)
        canvas.disc(
            width * rr,
            height * ((rr * 7) % 0.45),
            width * (0.03 + 0.06 * rr),
            warm,
            0.20,
        )
    return canvas

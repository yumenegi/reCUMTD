"""Render figure SVGs as high-resolution JPEGs for slides.

    uv run python -m analysis.jpegs [--out docs/pitch-figures] [--scale 6] [NAME ...]

Rasterizes report/figs/NAME.svg with headless Chromium (the SVG text is already outlines,
so no fonts are needed) and writes NAME.jpg on a white background. Names default to the
figures used in docs/pitch-outline.md. Regenerate the SVGs first
(`uv run sim figures`, `uv run python -m analysis.figures`).
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from analysis import data

FIGS = data.ROOT / "report" / "figs"
DEFAULT = [
    "obs-bunched-pair",
    "obs-bunched-pair-week",
    "obs-bunching-by-hour",
    "obs-passing-periods",
    "obs-headway-distribution",
    "trajectory-none",
    "trajectory-headway",
    "tradeoff-by-family",
]
CHROMIUM = "/usr/bin/chromium-browser"


def size_px(svg: Path) -> tuple[int, int]:
    head = svg.read_text()[:2000]
    w, h = (float(x) for x in re.search(r'width="([\d.]+)pt" height="([\d.]+)pt"', head).groups())
    return round(w * 4 / 3), round(h * 4 / 3)


def render(svg: Path, out: Path, scale: float, quality: int = 95) -> Path:
    w, h = size_px(svg)
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "page.html"
        html.write_text(
            f'<!doctype html><body style="margin:0;background:#fff"><img src="{svg.as_uri()}" width="{w}" height="{h}" style="display:block">'
        )
        png = Path(tmp) / "page.png"
        subprocess.run(
            [CHROMIUM, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files",
             f"--force-device-scale-factor={scale}", f"--window-size={w},{h}", f"--screenshot={png}", html.as_uri()],
            check=True, capture_output=True,
        )
        image = Image.open(png).convert("RGB")
    path = out / f"{svg.stem}.jpg"
    image.save(path, quality=quality, dpi=(96 * scale, 96 * scale))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=DEFAULT)
    ap.add_argument("--out", type=Path, default=data.ROOT / "docs" / "pitch-figures")
    ap.add_argument("--scale", type=float, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        path = render(FIGS / f"{name}.svg", args.out, args.scale)
        print(path, Image.open(path).size)


if __name__ == "__main__":
    main()

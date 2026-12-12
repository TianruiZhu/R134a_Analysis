"""Draw the three report figures from the analysis outputs.

The figure numbers match the report: ``sources_dumbbell`` is Fig. 1,
``quality_bars`` is Fig. 2 and ``predictions_scatter`` is Fig. 3.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

GREY = (104, 122, 136)
GREEN = (20, 104, 91)
INK = (23, 37, 48)
FONTS = ["Arial.ttf", "arial.ttf", "DejaVuSans.ttf"]


def font(size):
    """Return a TrueType face at ``size``, falling back to Pillow's default."""
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def canvas(w, h):
    """Create a white RGB canvas and its draw handle."""
    im = Image.new("RGB", (w, h), "white")
    return im, ImageDraw.Draw(im)


def quality_bars(metrics, dest):
    """Fig. 2: grouped held-out MAE by vapour-quality band."""
    im, d = canvas(1150, 640)
    bands = [("low", "x < 0.3"), ("mid", "0.3 ≤ x < 0.7"), ("high", "x ≥ 0.7")]
    left, right, top = 300, 1010, 150
    ticks = [0, 1000, 2000, 3000]
    xx = lambda v: left + (right - left) * v / 3200.0
    d.text((30, 22), "Mean absolute error, W/(m²·K)", font=font(36), fill=INK)
    for t in ticks:
        d.line((xx(t), top - 14, xx(t), 545), fill=(215, 222, 228), width=2)
        d.text((xx(t), 566), str(t), font=font(28), anchor="ma", fill=INK)
    colors = [GREY, GREEN]
    for j, (key, label) in enumerate(bands):
        y = top + j * 136
        d.text((left - 22, y + 40), label, font=font(32), anchor="rm", fill=INK)
        for i, val in enumerate(metrics["quality"][key]["mae"]):
            h = y + i * 56
            d.rectangle((left, h, xx(val), h + 44), fill=colors[i])
            d.text((xx(val) + 14, h + 12), f"{val:,.0f}", font=font(28), fill=INK)
    for i, label in enumerate(["Linear regression", "Random forest"]):
        x = 30 + 380 * i
        d.rectangle((x, 84, x + 40, 104), fill=colors[i])
        d.text((x + 52, 74), label, font=font(28), fill=INK)
    im.save(dest)


def sources_dumbbell(metrics, dest):
    """Fig. 1: leave-one-source-out MAE per source, worst linear first."""
    rows = sorted(metrics["loso"].items(), key=lambda kv: -kv[1]["mae"][0])
    im, d = canvas(1150, 900)
    left, right, top, step = 250, 1010, 130, 40
    xx = lambda v: left + (right - left) * v / 4700.0
    d.text((30, 20), "Leave-one-source-out MAE, W/(m²·K)", font=font(36), fill=INK)
    for t in [0, 1000, 2000, 3000, 4000]:
        d.line((xx(t), top - 12, xx(t), top + step * len(rows) + 6),
               fill=(215, 222, 228), width=2)
        d.text((xx(t), top + step * len(rows) + 20), str(t),
               font=font(26), anchor="ma", fill=INK)
    for k, (name, v) in enumerate(rows):
        lin, rf = v["mae"]
        y = top + k * step
        d.line((xx(lin), y, xx(rf), y), fill=(198, 206, 212), width=6)
        d.ellipse((xx(lin) - 9, y - 9, xx(lin) + 9, y + 9), fill=GREY)
        d.ellipse((xx(rf) - 9, y - 9, xx(rf) + 9, y + 9), fill=GREEN)
        d.text((left - 18, y), f"{name.replace('Sheet', 'S')} ({v['n']})",
               font=font(24), anchor="rm", fill=INK)
    for i, label in enumerate(["Linear", "Forest"]):
        x = 30 + 200 * i
        d.ellipse((x, 74, x + 18, 92), fill=[GREY, GREEN][i])
        d.text((x + 28, 66), label, font=font(26), fill=INK)
    im.save(dest)


def predictions_scatter(dest, csv):
    """Fig. 3: predicted against measured coefficient, grouped validation."""
    df = pd.read_csv(csv)
    im = Image.new("RGBA", (1150, 800), "white")
    d = ImageDraw.Draw(im)
    left, right, top, bottom = 195, 1010, 80, 640
    lo, hi = 400.0, 30000.0
    span = np.log10(hi) - np.log10(lo)
    lx = lambda v: left + (right - left) * (np.log10(v) - np.log10(lo)) / span
    ly = lambda v: bottom - (bottom - top) * (np.log10(v) - np.log10(lo)) / span
    for t in [500, 1000, 2000, 5000, 10000, 20000]:
        d.line((lx(t), top, lx(t), bottom), fill=(228, 233, 237), width=2)
        d.line((left, ly(t), right, ly(t)), fill=(228, 233, 237), width=2)
        label = f"{t//1000}k" if t >= 1000 else str(t)
        d.text((lx(t), bottom + 18), label, font=font(26), anchor="ma", fill=INK)
        d.text((left - 14, ly(t)), label, font=font(26), anchor="rm", fill=INK)
    for f, width in [(0.7, 2), (1.0, 4), (1.3, 2)]:
        col = (23, 37, 48) if f == 1.0 else (200, 40, 50)
        d.line((lx(lo), ly(lo * f), lx(hi), ly(hi * f)), fill=col, width=width)
    colors = [(70, 120, 180), (215, 150, 40), (190, 45, 60)]
    labels = ["x < 0.3", "0.3 ≤ x < 0.7", "x ≥ 0.7"]
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    bands = [df.quality < 0.3,
             (df.quality >= 0.3) & (df.quality < 0.7),
             df.quality >= 0.7]
    for k, band in enumerate(bands):
        sub = df[band]
        for xv, yv in zip(sub.h, sub.pred_forest):
            px, py = lx(xv), ly(yv)
            if left <= px <= right and top <= py <= bottom:
                ld.ellipse((px - 4, py - 4, px + 4, py + 4), fill=colors[k] + (110,))
    im = Image.alpha_composite(im, layer).convert("RGB")
    d = ImageDraw.Draw(im)
    d.text((30, 18), "Predicted against measured h, grouped validation",
           font=font(34), fill=INK)
    d.text(((left + right) / 2, bottom + 56), "Measured h, W/(m²·K)",
           font=font(30), anchor="ma", fill=INK)
    tmp = Image.new("RGBA", (400, 42), (0, 0, 0, 0))
    ImageDraw.Draw(tmp).text((0, 0), "Predicted h, W/(m²·K)", font=font(30),
                             fill=INK + (255,))
    rot = tmp.rotate(90, expand=True).crop((0, 0, 42, 400))
    im.paste(rot, (14, int((top + bottom) / 2 - 200)), rot)
    for k, label in enumerate(labels):
        x = 195 + 240 * k
        d.ellipse((x, 96, x + 16, 112), fill=colors[k])
        d.text((x + 24, 88), label, font=font(26), fill=INK)
    d.text((right - 96, top + 150), "±30%", font=font(26), fill=(200, 40, 50))
    im.save(dest)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory produced by analyse.py")
    args = parser.parse_args()
    work = args.results
    metrics = json.loads((work / "metrics.json").read_text(encoding="utf-8"))
    if not (work / "predictions.csv").exists():
        raise SystemExit("predictions.csv missing: run analyse.py first")
    sources_dumbbell(metrics, work / "figure1_sources.png")
    quality_bars(metrics, work / "figure2_quality.png")
    predictions_scatter(work / "figure3_predictions.png", work / "predictions.csv")
    print("figures written")

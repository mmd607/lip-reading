"""docs/demo.gif: the first six test clips of results/adapt_far.json, good and bad ones alike."""

import json
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lipread import face  # noqa: E402
from lipread.grid import sentence  # noqa: E402

BOLD = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
BIG, SMALL = ImageFont.truetype(BOLD, 21), ImageFont.truetype(BOLD, 12)
GREEN, RED, GREY, INK = "#0f766e", "#c2410c", "#64748b", "#0f172a"
W, H, CLIPS, STEP = 800, 288, 6, 3


def words(draw, y, title, said, read):
    draw.text((384, y), title, GREY, SMALL)
    a, b, x = said.split(), read.split(), 384
    right = {j for m in SequenceMatcher(None, a, b, False).get_matching_blocks() for j in range(m.b, m.b + m.size)}
    for j, word in enumerate(b):
        draw.text((x, y + 18), word, INK if title == "SAID" else GREEN if j in right else RED, BIG)
        x += draw.textlength(word + " ", BIG)


examples = json.loads((ROOT / "results/adapt_far.json").read_text("utf-8"))["examples"][:CLIPS]
crops = sorted((ROOT / "data/grid/crops").glob("s5_*.npz"))[:CLIPS]
frames = []
for n, (path, e) in enumerate(zip(crops, examples), 1):
    name = path.stem.split("_")[1]
    assert sentence(name) == e["said"]
    mouth = np.load(path)["full"]
    video = list(face.read_frames(ROOT / f"data/grid/clips/s5/{name}.mpg"))
    for i in range(0, len(video), STEP):
        page = Image.new("RGB", (W, H), "white")
        page.paste(Image.fromarray(cv2.resize(video[i], (360, 288))[..., ::-1]), (0, 0))
        crop = Image.fromarray(mouth[min(i, len(mouth) - 1)]).convert("RGB")
        page.paste(crop, (264, 192))
        draw = ImageDraw.Draw(page)
        draw.rectangle((263, 191, 360, 288), outline="white", width=2)
        words(draw, 24, "SAID", e["said"], e["said"])
        words(draw, 92, "READ FROM THE LIPS, GENERAL MODEL", e["said"], e["before"])
        words(draw, 160, "AFTER LEARNING FROM TWO OTHER PEOPLE", e["said"], e["after"])
        draw.text((384, 252), f"no sound used  ·  test clip {n} of {CLIPS}  ·  video: GRID corpus", GREY, SMALL)
        frames.append(page)
run = [
    "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{frames[0].height}",
    "-r", str(25 / STEP), "-i", "-", "-vf",
    "split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
    str(ROOT / "docs/demo.gif"),
]  # one palette for the whole film, otherwise colours flicker
subprocess.run(run, input=b"".join(p.tobytes() for p in frames), check=True)

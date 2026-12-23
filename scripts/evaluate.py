"""Measurements on GRID crops made by scripts/prepare_grid.py. Results go to results/*.json.

    python scripts/evaluate.py tune       # decoder settings, on speaker s4
    python scripts/evaluate.py distance   # word error against mouth size, on s5
    python scripts/evaluate.py adapt      # learn from s2+s3, choose on s4, report on s5
    python scripts/evaluate.py adapt_far  # the same, but every clip is also shown from far away

Add --adapted or --adapted-far to measure distance with the result of one of the two.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipread import face  # noqa: E402
from lipread.adapt import Example, adapt, load_adapter  # noqa: E402
from lipread.decode import transcribe  # noqa: E402
from lipread.grid import sentence  # noqa: E402
from lipread.metrics import edit_distance, wer  # noqa: E402
from lipread.model import load_pretrained  # noqa: E402
from lipread.tokenizer import Tokenizer  # noqa: E402

CROPS, RESULTS, WEIGHTS = ROOT / "data/grid/crops", ROOT / "results", ROOT / "weights"
SIZES = (24, 18, 14, 11, 8)


def load(speaker: str, key: str = "full"):
    """[(crops, sentence, mouth pixels)] for one speaker, in a fixed order."""
    out = []
    for path in sorted(CROPS.glob(f"{speaker}_*.npz")):
        with np.load(path) as z:
            if key in z:
                out.append((z[key], sentence(path.stem.split("_")[1]), float(z[f"{key}_px"])))
    return out


def read(model, tok, clips, **search) -> list[str]:
    return [transcribe(model, tok, face.to_input(c), **search).text if len(c) else "" for c, *_ in clips]


def interval(refs, hyps, seed=0) -> list[float]:
    """95% bootstrap interval of the word error rate over clips."""
    errors = np.array([edit_distance(r.upper().split(), h.upper().split()) for r, h in zip(refs, hyps)])
    words = np.array([len(r.split()) for r in refs])
    pick = np.random.default_rng(seed).integers(0, len(refs), (2000, len(refs)))
    return np.percentile(errors[pick].sum(1) / words[pick].sum(1), [2.5, 97.5]).round(3).tolist()


def score(clips, hyps) -> dict:
    refs = [s for _, s, _ in clips]
    exact = np.mean([r.upper() == h for r, h in zip(refs, hyps)])
    return {"clips": len(refs), "wer": round(wer(refs, hyps), 3), "ci95": interval(refs, hyps), "sentences_right": round(float(exact), 3)}


def tune(model, tok):
    clips = load("s4")
    rows = []
    for weight in (0.1, 0.3, 0.5):
        for bonus in (0.0, 0.5, 1.0):
            hyps = read(model, tok, clips, beam=10, ctc_weight=weight, length_bonus=bonus)
            rows.append({"ctc_weight": weight, "length_bonus": bonus, **score(clips, hyps)})
            print(rows[-1], flush=True)
    return rows


def distance(model, tok):
    rows = []
    for key in ("full", *(f"px{s}" for s in SIZES)):
        clips = load("s5", key)
        if key == "full":  # same clips as the shrunken versions
            names = [p for p in sorted(CROPS.glob("s5_*.npz"))]
            has = [f"px{SIZES[0]}" in np.load(p) for p in names]
            clips = [c for c, h in zip(clips, has) if h]
        hyps = read(model, tok, clips)
        found = [c for c in clips if len(c[0])]
        rows.append({
            "size": key,
            "mouth_px": round(float(np.median([c[2] for c in found])), 1) if found else None,
            "face_found": round(len(found) / len(clips), 3),
            **score(clips, hyps),
            "example": [clips[0][1], hyps[0].lower()],
        })
        print(rows[-1], flush=True)
    return rows


def adaptation(model, tok, far=0):
    train = [Example(c, s, sp) for sp in ("s2", "s3") for c, s, _ in load(sp)]
    held = [Example(c, s, "s4") for c, s, _ in load("s4")]
    test = load("s5")
    before = read(model, tok, test)
    report = adapt(model, tok, train, held, WEIGHTS / ("grid_adapter_far.pt" if far else "grid_adapter.pt"), epochs=5 + far, far_copies=far, progress=lambda r: print(r, flush=True))
    after = read(model, tok, test)
    show = [{"said": s, "before": b.lower(), "after": a.lower()} for (_, s, _), b, a in zip(test, before, after)][:8]
    return {
        "train_clips": len(train), "choice": {"before": report.wer_before, "after": report.wer_after},
        "history": report.history, "test_before": score(test, before), "test_after": score(test, after), "examples": show,
    }


if __name__ == "__main__":
    what = sys.argv[1]
    begin = time.time()
    network, tokenizer = load_pretrained(WEIGHTS / "model.safetensors", "cuda", __import__("torch").float16), Tokenizer()
    if "--adapted-far" in sys.argv:
        load_adapter(network, WEIGHTS / "grid_adapter_far.pt")
        name = f"{what}_adapted_far"
    elif "--adapted" in sys.argv:
        load_adapter(network, WEIGHTS / "grid_adapter.pt")
        name = f"{what}_adapted"
    else:
        name = what
    result = {"tune": tune, "distance": distance, "adapt": adaptation, "adapt_far": lambda m, t: adaptation(m, t, 2)}[what](network, tokenizer)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1), "utf-8")
    print("seconds", round(time.time() - begin))

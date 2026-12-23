"""docs/distance.png from results/distance*.json"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
fig, ax = plt.subplots(figsize=(7.2, 4))
for name, label, colour, at in (
    ("distance", "general model", "#c2410c", (25, 81)),
    ("distance_adapted", "after learning from 2 other speakers", "#a16207", (22, 38)),
    ("distance_adapted_far", "the same, also shown from far away", "#0f766e", (9, 8)),
):
    rows = json.loads((ROOT / f"results/{name}.json").read_text())
    x, y = [r["mouth_px"] for r in rows], [100 * r["wer"] for r in rows]
    ax.fill_between(x, [100 * r["ci95"][0] for r in rows], [100 * r["ci95"][1] for r in rows], color=colour, alpha=0.15, lw=0)
    ax.plot(x, y, "o-", color=colour, lw=2, ms=6)
    ax.text(*at, label, color=colour, fontweight="bold")
ax.set(xlabel="mouth width in the video (pixels)", ylabel="words wrong (%)", ylim=(0, 105), xlim=(5, 43))
ax.set_title("The farther the speaker, the fewer words survive", loc="left", fontweight="bold")
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "docs/distance.png", dpi=160)

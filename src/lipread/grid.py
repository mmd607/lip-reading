"""The GRID corpus (Cooke et al., 2006, CC BY 4.0): six-word commands, text coded in file names."""

from __future__ import annotations

from pathlib import Path

VERB = {"b": "bin", "l": "lay", "p": "place", "s": "set"}
COLOUR = {"b": "blue", "g": "green", "r": "red", "w": "white"}
PLACE = {"a": "at", "b": "by", "i": "in", "w": "with"}
DIGIT = dict(zip("z123456789", "zero one two three four five six seven eight nine".split()))
ADVERB = {"a": "again", "n": "now", "p": "please", "s": "soon"}


def sentence(path: str | Path) -> str:
    """'bbaf1n.mpg' -> 'bin blue at f one now'"""
    verb, colour, place, letter, digit, adverb = Path(path).stem
    return " ".join((VERB[verb], COLOUR[colour], PLACE[place], letter, DIGIT[digit], ADVERB[adverb]))

"""Unigram sub-word tokenizer that reads a SentencePiece .model file directly.

Only the two operations this project needs: text -> ids (Viterbi) and ids -> text.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "assets"
SPACE = "\u2581"


ONES = (
    "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN FIFTEEN SIXTEEN "
    "SEVENTEEN EIGHTEEN NINETEEN"
).split()
TENS = "TWENTY THIRTY FORTY FIFTY SIXTY SEVENTY EIGHTY NINETY".split()


def spell(match: re.Match) -> str:
    """Speech recognisers write '9', lips say 'nine'. Numbers from 100 on are left alone."""
    n = int(match[0])
    if n < 20:
        words = ONES[n]
    elif n < 100:
        words = TENS[n // 10 - 2] + (f" {ONES[n % 10]}" if n % 10 else "")
    else:
        words = match[0]
    return f" {words} "


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, i


def _fields(buf: bytes):
    """Iterate over (field number, value) of one protobuf message."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        kind = key & 7
        if kind == 0:
            value, i = _varint(buf, i)
        elif kind == 2:
            n, i = _varint(buf, i)
            value, i = buf[i : i + n], i + n
        elif kind == 5:
            value, i = struct.unpack("<f", buf[i : i + 4])[0], i + 4
        elif kind == 1:
            value, i = struct.unpack("<d", buf[i : i + 8])[0], i + 8
        else:
            raise ValueError(f"unsupported protobuf wire type {kind}")
        yield key >> 3, value


class Tokenizer:
    def __init__(self, assets: str | Path = ASSETS):
        assets = Path(assets)
        lines = (assets / "unigram5000_units.txt").read_text("utf-8").splitlines()
        units = [line.split()[0] for line in lines]
        self.tokens = ["<blank>", *units, "<eos>"]  # index 0 is the CTC blank
        self.ids = {u: i for i, u in enumerate(self.tokens)}
        self.unk = self.ids["<unk>"]
        self.scores: dict[str, float] = {}
        for number, value in _fields((assets / "unigram5000.model").read_bytes()):
            if number == 1:  # repeated SentencePiece {1: piece, 2: score, 3: type}
                piece = dict(_fields(value))
                if piece.get(3, 1) == 1:
                    self.scores[piece[1].decode("utf-8")] = piece.get(2, 0.0)
        self.max_len = max(map(len, self.scores))
        self.unk_score = min(self.scores.values()) - 10.0

    def __len__(self) -> int:
        return len(self.tokens)

    @staticmethod
    def normalise(text: str) -> str:
        """Upper case letters, digits and apostrophes: the alphabet the model was trained on."""
        text = text.upper().replace("\u2019", "'")
        text = re.sub(r"(?<![0-9.,])[0-9]{1,2}(?![0-9]|[.,][0-9]|ST|ND|RD|TH)", spell, text)
        return " ".join(re.sub(r"[^A-Z0-9' ]+", " ", text).split())

    def pieces(self, text: str) -> list[str]:
        s = SPACE + self.normalise(text).replace(" ", SPACE)
        if s == SPACE:
            return []
        best = [0.0] + [-1e18] * len(s)
        back = [0] * (len(s) + 1)
        for end in range(1, len(s) + 1):
            for start in range(max(0, end - self.max_len), end):
                score = self.scores.get(s[start:end])
                if score is None:
                    if end - start > 1:
                        continue
                    score = self.unk_score
                if best[start] + score > best[end]:
                    best[end], back[end] = best[start] + score, start
        out, end = [], len(s)
        while end:
            out.append(s[back[end] : end])
            end = back[end]
        return out[::-1]

    def encode(self, text: str) -> list[int]:
        return [self.ids.get(p, self.unk) for p in self.pieces(text)]

    def decode(self, ids) -> str:
        text = "".join(self.tokens[i] for i in ids if 0 < i < len(self.tokens) - 1)
        return text.replace(SPACE, " ").strip()

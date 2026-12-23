"""Teach the lip reader from the user's own videos: the sound track is the teacher.

Speech recognition on the audio gives the words and their times; the matching mouth crops are
the inputs. Only the upper part of the network is trained. The lower part is frozen, so its
output is computed once per clip and everything fits on a 6 GB GPU.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from . import face
from .decode import transcribe
from .distance import shrink
from .metrics import wer
from .model import LipReader
from .pipeline import locate
from .tokenizer import Tokenizer


@dataclass
class Example:
    crops: np.ndarray  # (T, 96, 96) uint8
    text: str
    source: str  # video it came from; whole videos are held out, never single clips


def group_words(words: list[tuple[float, float, str]], pause: float = 0.5, longest: float = 8.0):
    """Join timed words into clips, breaking at pauses and before `longest` seconds."""
    groups: list[list[tuple[float, float, str]]] = []
    for w in words:
        if groups and w[0] - groups[-1][-1][1] < pause and w[1] - groups[-1][0][0] <= longest:
            groups[-1].append(w)
        else:
            groups.append([w])
    return [(g[0][0], g[-1][1], " ".join(w[2].strip() for w in g)) for g in groups]


def hear(video: str | Path, size: str = "small.en", device: str | None = None) -> list[tuple[float, float, str]]:
    """Timed words from the audio track, with a locally stored Whisper model."""
    from faster_whisper import WhisperModel

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    whisper = WhisperModel(size, device=device, compute_type="int8")
    segments, _ = whisper.transcribe(str(video), language="en", word_timestamps=True, vad_filter=True)
    return [(w.start, w.end, w.word) for s in segments for w in (s.words or []) if w.probability > 0.5]


def examples_from_video(video: str | Path, detect: Callable, words=None, margin: float = 0.2) -> list[Example]:
    """Cut a talking video with sound into (mouth crops, text) pairs."""
    words = hear(video) if words is None else words
    found = locate(video, detect)
    out = []
    for start, end, text in group_words(words):
        a, b = int(max(start - margin, 0) * face.FPS), int((end + margin) * face.FPS)
        b = min(b, len(found.track.points))
        if b - a < 15 or found.track.seen[a:b].mean() < 0.9:
            continue
        transforms = face.crop_transforms(found.track.filled()[a:b])
        out.append(Example(face.crop_mouths(face.read_frames(video), transforms, a), text, str(video)))
    return out


def trainable(model: LipReader, top_layers: int):
    """Names of the parameters that adaptation may change."""
    first = len(model.encoder.encoders) - top_layers
    heads = tuple(f"encoder.encoders.{i}." for i in range(first, first + top_layers))
    return [n for n, _ in model.named_parameters() if n.startswith((*heads, "encoder.after_norm", "ctc.", "decoder."))]


class _Upper(torch.nn.Module):
    """The trainable top of the network, fed with cached lower-layer features."""

    def __init__(self, model: LipReader, top_layers: int):
        super().__init__()
        self.model, self.first = model, len(model.encoder.encoders) - top_layers

    def features(self, clip: torch.Tensor) -> torch.Tensor:
        """Output of the frozen part for one clip."""
        encoder, grabbed = self.model.encoder, {}
        layer = encoder.encoders[self.first]
        hook = layer.register_forward_pre_hook(lambda _, args: grabbed.update(x=args[0]))
        try:
            encoder(clip[None])
        finally:
            hook.remove()
        return grabbed["x"][0]

    def encode(self, x, lengths):
        from .model import sinusoid

        encoder, t = self.model.encoder, x.shape[1]
        pos = sinusoid(torch.arange(t - 1, -t, -1, device=x.device), encoder.dim)[None]
        mask = (torch.arange(t, device=x.device)[None] < lengths[:, None])[:, None, None]
        for layer in encoder.encoders[self.first :]:
            x = layer(x, pos, mask)
        return encoder.after_norm(x), mask


@dataclass
class Report:
    wer_before: float
    wer_after: float
    history: list[dict]
    kept: bool  # False when training did not help on the held-out videos


def evaluate(model, tokenizer, examples: list[Example], beam: int = 10) -> float:
    said = [transcribe(model, tokenizer, face.to_input(e.crops), beam).text for e in examples]
    return wer([tokenizer.normalise(e.text) for e in examples], said)


def adapt(
    model: LipReader,
    tokenizer: Tokenizer,
    train: list[Example],
    held_out: list[Example],
    out: str | Path,
    epochs: int = 8,
    lr: float = 3e-5,
    batch: int = 6,
    top_layers: int = 2,
    far_copies: int = 2,
    seed: int = 0,
    progress: Callable[[dict], None] | None = None,
) -> Report:
    """Fine-tune on `train`; keep the epoch that reads `held_out` best, or nothing at all.

    Every clip is also shown `far_copies` times as if filmed from farther away (mouth 7 to 24
    pixels wide), and then the held-out clips are judged both as they are and from far away.
    """
    if not train or not held_out:
        raise ValueError("adaptation needs clips from at least two different videos")
    if {e.source for e in train} & {e.source for e in held_out}:
        raise ValueError("a video may not be in both the training and the held-out set")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    p = next(model.parameters())
    device, dtype = p.device, p.dtype
    names = trainable(model, top_layers)
    if far_copies:
        held_out = held_out + [
            Example(shrink(e.crops, (10, 14, 20)[i % 3], np.random.default_rng(i)), e.text, e.source)
            for i, e in enumerate(held_out)
        ]
    before = evaluate(model, tokenizer, held_out)

    upper = _Upper(model.eval(), top_layers)
    data = []
    with torch.inference_mode():
        for e in train:
            ids = tokenizer.encode(e.text)
            if not ids or len(ids) * 2 > len(e.crops):  # unusable alignment
                continue
            clip = face.to_input(e.crops)
            looks = [clip, clip.flip(-1)]
            for k in range(far_copies):
                small = face.to_input(shrink(e.crops, rng.uniform(7, 24), rng))
                looks.append(small.flip(-1) if k % 2 else small)
            variants = [upper.features(c.to(device, dtype)).float().cpu() for c in looks]
            data.append((variants, torch.tensor(ids)))
    if not data:
        raise ValueError("no usable training clips")

    params = dict(model.named_parameters())
    start = {n: params[n].detach().to("cpu", copy=True) for n in names}
    model.requires_grad_(False)
    for n in names:  # master weights in float32, arithmetic in autocast float16
        params[n].data = params[n].data.float()
        params[n].requires_grad_(True)
    upper_layers = model.encoder.encoders[upper.first :]
    norms = [m for m in upper_layers.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    for m in norms:  # their statistics must share the type of their weights
        m.running_mean, m.running_var = m.running_mean.float(), m.running_var.float()
    optimiser = torch.optim.AdamW([params[n] for n in names], lr, betas=(0.9, 0.98), weight_decay=0.01)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    steps = max(epochs * -(-len(data) // batch), 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=steps + 1, pct_start=0.2)

    best, best_state, history = before, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        for module in model.modules():  # statistics from a handful of clips would hurt
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        order, losses = rng.permutation(len(data)), []
        for i in range(0, len(order), batch):
            chosen = [data[j] for j in order[i : i + batch]]
            feats = [v[rng.integers(len(v))].clone() for v, _ in chosen]
            for f in feats:  # hide short moments so that context is learned too
                at = int(rng.integers(0, max(len(f) - 5, 1)))
                f[at : at + int(rng.integers(0, 6))] = 0
            lengths = torch.tensor([len(f) for f in feats], device=device)
            x = pad_sequence(feats, batch_first=True).to(device)
            y = pad_sequence([t for _, t in chosen], batch_first=True, padding_value=model.IGNORE).to(device)
            with torch.autocast(device.type, torch.float16, enabled=use_amp):
                loss = model.loss(*upper.encode(x, lengths), lengths, y)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_([params[n] for n in names], 5.0)
            before_step = scaler.get_scale()
            scaler.step(optimiser)
            scaler.update()
            if scaler.get_scale() >= before_step:  # the step was not skipped for overflow
                schedule.step()
            losses.append(loss.item())
        model.eval()
        with torch.autocast(device.type, torch.float16, enabled=use_amp):
            now = evaluate(model, tokenizer, held_out)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "wer": now}
        history.append(row)
        if progress:
            progress(row)
        if now < best:
            best = now
            best_state = {n: params[n].detach().to("cpu", torch.float16, copy=True) for n in names}

    for n in names:
        source = start[n] if best_state is None else best_state[n]
        params[n].data = source.to(device, dtype)
    for m in norms:
        m.running_mean, m.running_var = m.running_mean.to(dtype), m.running_var.to(dtype)
    model.requires_grad_(False)
    if best_state is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(copy.copy(best_state), out)
    return Report(before, best, history, best_state is not None)


def load_adapter(model: LipReader, path: str | Path) -> None:
    state = torch.load(path, map_location="cpu", weights_only=True)
    params = dict(model.named_parameters())
    unknown = set(state) - set(params)
    if unknown:
        raise ValueError(f"adapter does not fit this model: {sorted(unknown)[:3]}")
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value)

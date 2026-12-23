"""Joint CTC / attention beam search with word-level confidence."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .model import LipReader
from .tokenizer import SPACE, Tokenizer

NEG = float("-inf")
# The published settings. On GRID speaker s4 no other choice was clearly better (results/tune.json).
CTC_WEIGHT, LENGTH_BONUS = 0.1, 0.0


@dataclass
class Transcript:
    text: str = ""
    confidence: float = 0.0  # geometric mean of the decoder's token probabilities
    words: list[tuple[str, float]] = field(default_factory=list)


class CTCPrefixScorer:
    """log P(prefix...) under CTC for many candidate extensions at once.

    The usual frame-by-frame recursion is linear in the log domain, so every candidate is
    solved with cumulative sums instead of a Python loop over time.
    """

    def __init__(self, logp: torch.Tensor, blank: int):
        self.logp = logp.double()  # (T, V)
        self.blank = blank
        self.cum_blank = self.logp[:, blank].cumsum(0)

    def initial(self):
        """State of the empty prefix: (ending in a token, ending in blank), each (1, T)."""
        blank = self.cum_blank[None]
        return torch.full_like(blank, NEG), blank

    @staticmethod
    def _shift(x, first):
        return torch.cat((torch.full_like(x[..., :1], first), x[..., :-1]), -1)

    def extend(self, state, last, candidates, empty: bool):
        """state: (B, T) pair; last: (B,) previous token; candidates: (B, K).

        Returns prefix scores (B, K) and the new state pair (B, K, T).
        """
        r_n, r_b = state
        total = torch.logaddexp(r_n, r_b)
        repeat = (candidates == last[:, None])[..., None]
        phi = self._shift(torch.where(repeat, r_b[:, None], total[:, None]), 0.0 if empty else NEG)
        logp = self.logp[:, candidates].permute(1, 2, 0)  # (B, K, T)
        cum = logp.cumsum(-1)
        new_n = cum + torch.logcumsumexp(phi - self._shift(cum, 0.0), -1)
        cum_b = self.cum_blank
        new_b = cum_b + torch.logcumsumexp(self._shift(new_n, NEG) - self._shift(cum_b, 0.0), -1)
        return torch.logsumexp(phi + logp, -1), (new_n, new_b)

    @staticmethod
    def finish(state):
        """log P(prefix is the complete output)."""
        return torch.logaddexp(state[0][:, -1], state[1][:, -1])


@torch.inference_mode()
def beam_search(
    model: LipReader, memory: torch.Tensor, beam: int = 20, ctc_weight: float = CTC_WEIGHT,
    length_bonus: float = LENGTH_BONUS, max_ratio: float = 0.6,
) -> tuple[list[int], list[float]]:
    """Decode one utterance. memory: (T, dim). Returns token ids and their probabilities."""
    device, frames = memory.device, memory.shape[0]
    ctc = CTCPrefixScorer(model.ctc(memory), model.BLANK)
    state = ctc.initial()
    ctc_prev = torch.zeros(1, dtype=torch.double, device=device)
    score = torch.zeros(1, dtype=torch.double, device=device)
    ids = torch.full((1, 1), model.sos, device=device)
    probs = torch.zeros(1, 0, device=device)
    caches = None
    finished: list[tuple[float, list[int], list[float]]] = []

    for step in range(max(4, int(frames * max_ratio))):
        logits, caches = model.decoder.step(ids[:, -1], step, memory.expand(len(ids), -1, -1), caches)
        logp = logits.float().log_softmax(-1).double()

        end = score + (1 - ctc_weight) * logp[:, model.eos] + ctc_weight * (ctc.finish(state) - ctc_prev)
        # Callers only pass stretches with a visible, moving mouth, so "said nothing" is not an answer.
        for i in range(len(ids) if step else 0):
            if end[i] > NEG:
                p = probs[i].tolist() + [logp[i, model.eos].exp().item()]
                finished.append((end[i].item(), ids[i, 1:].tolist(), p))
        finished = sorted(finished, key=lambda h: -h[0])[:beam]

        open_logp = logp.clone()
        open_logp[:, [model.BLANK, model.eos]] = NEG
        att, cand = open_logp.topk(int(beam * 1.5), -1)
        ctc_new, new_state = ctc.extend(state, ids[:, -1], cand, empty=step == 0)
        total = score[:, None] + length_bonus + (1 - ctc_weight) * att + ctc_weight * (ctc_new - ctc_prev[:, None])
        score, flat = total.flatten().topk(min(beam, total.numel()))
        keep = score > NEG
        score, flat = score[keep], flat[keep]
        # Without the bonus scores only fall as hypotheses grow, so nothing open can overtake a
        # better finished one; with it, allow for a few more tokens' worth of gain.
        if not len(score) or (finished and finished[0][0] >= score[0].item() + 5 * length_bonus):
            break
        parent, col = flat // cand.shape[1], flat % cand.shape[1]
        ids = torch.cat((ids[parent], cand[parent, col][:, None]), 1)
        probs = torch.cat((probs[parent], att[parent, col].exp().float()[:, None]), 1)
        state = tuple(s[parent, col] for s in new_state)
        ctc_prev = ctc_new[parent, col]
        caches = [c[parent] for c in caches]

    return (finished[0][1], finished[0][2]) if finished else ([], [])


def to_words(tokenizer: Tokenizer, ids: list[int], probs: list[float]) -> list[tuple[str, float]]:
    """Merge sub-word pieces into words; a word is as sure as its least certain piece."""
    words: list[tuple[str, float]] = []
    for i, p in zip(ids, probs):
        piece = tokenizer.tokens[i]
        if piece.startswith(SPACE) or not words:
            words.append((piece.lstrip(SPACE), p))
        else:
            words[-1] = (words[-1][0] + piece, min(words[-1][1], p))
    return [w for w in words if w[0]]


@torch.inference_mode()
def transcribe(model: LipReader, tokenizer: Tokenizer, clip: torch.Tensor, beam: int = 20, **search) -> Transcript:
    """clip: (T, 1, 88, 88), already normalised."""
    p = next(model.parameters())
    memory, _ = model.encoder(clip[None].to(p.device, p.dtype))
    ids, probs = beam_search(model, memory[0], beam, **search)
    if not ids:
        return Transcript()
    confidence = torch.tensor(probs).clamp_min(1e-9).log().mean().exp().item()
    return Transcript(tokenizer.decode(ids), confidence, to_words(tokenizer, ids, probs))

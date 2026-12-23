"""Which topic is a (noisy, lip-read) transcript about?

A Dirichlet-multinomial text model. It starts from a small seed vocabulary per topic, so it
works before any training, and every labelled transcript the user adds moves it from the
seeds towards the user's own speakers and subjects. It can also answer "unclear".
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SEEDS: dict[str, str] = {
    "Technology": "computer software data internet phone app code program digital machine robot network online "
    "technology device screen algorithm engineer artificial intelligence website system server security chip",
    "Health": "health doctor hospital patient disease medicine medical cancer brain heart blood drug treatment "
    "pain body virus surgery nurse diet sleep exercise clinic mental symptom cure vaccine",
    "Business & money": "money business company market sell buy price bank economy customer invest investment profit "
    "job work budget tax trade product startup sales finance cost income pay industry",
    "Education": "school student teacher learn teach class university education book study exam lesson college "
    "course knowledge homework professor lecture read write kids classroom degree graduate",
    "Politics & society": "government president law vote country political election policy war justice rights citizen "
    "democracy congress police minister state nation peace freedom refugee community court power",
    "Science & nature": "science scientist planet earth space water ocean climate animal energy universe star ice "
    "species forest research experiment physics biology chemistry carbon temperature sun sea tree",
    "Sports": "game team player ball win football soccer basketball coach match score run race sport goal league "
    "champion training season athlete tennis stadium referee tournament medal",
    "Food & cooking": "food eat cook kitchen recipe restaurant chicken bread meat fruit vegetable sugar salt cheese "
    "dinner lunch breakfast taste oil butter coffee cake rice drink soup oven",
    "Travel": "travel trip flight airport hotel city beach plane train ticket passport tourist visit vacation holiday "
    "road car luggage map island tour journey abroad drive bus",
    "Family & feelings": "family mother father love child baby friend home sister brother feel happy sad marriage wife "
    "husband daughter son parents afraid cry laugh lonely heart together dream",
}

STOP = frozenset(
    "a an the and or but if so of to in on at for from with by as is are was were be been being am do does did have has "
    "had i you he she it we they me him her us them my your his its our their this that these those there here what "
    "which who when where why how not no yes can could will would shall should may might must just very really about "
    "into out up down over then than because all some any one two get got go going know think like want say said see "
    "thing things people time way lot okay well now also more most much many i'm it's don't that's we're you're "
    "i've can't didn't they're let's".split()
)


def stem(word: str) -> str:
    """Light suffix stripping, enough to join 'teaching', 'teaches' and 'teach'."""
    w = word.lower().strip("'").removesuffix("'s")
    for end, repl in (("ies", "y"), ("sses", "ss"), ("ches", "ch"), ("shes", "sh"), ("ing", ""), ("ed", ""), ("s", "")):
        if w.endswith(end) and len(w) - len(end) >= 3 and not w.endswith("ss" if end == "s" else "\0"):
            w = w[: -len(end)] + repl
            if end in ("ing", "ed") and w[-1] == w[-2] and w[-1] not in "ls":
                w = w[:-1]
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


def content_words(text: str) -> list[str]:
    return [stem(w) for w in text.lower().split() if w not in STOP and len(w) > 2]


@dataclass
class TopicResult:
    ranked: list[tuple[str, float]]  # every topic with its probability, best first
    evidence: list[tuple[str, float]]  # words that speak for the best topic
    support: float  # confidence-weighted number of known topic words

    def label(self, min_support: float = 1.5, min_probability: float = 0.5) -> str | None:
        """The topic, or None when the transcript does not justify an answer."""
        if self.support < min_support or not self.ranked or self.ranked[0][1] < min_probability:
            return None
        return self.ranked[0][0]


class TopicModel:
    def __init__(self, seeds: dict[str, str] | None = None, seed_weight: float = 1.0, smoothing: float = 0.1):
        seeds = SEEDS if seeds is None else seeds
        self.seed_weight, self.smoothing = seed_weight, smoothing
        self.counts = {t: Counter({stem(w): seed_weight for w in words.split()}) for t, words in seeds.items()}

    @property
    def topics(self) -> list[str]:
        return list(self.counts)

    def learn(self, topic: str, text: str) -> int:
        """Add one labelled transcript (a new topic name creates a topic). Returns words used."""
        words = content_words(text)
        self.counts.setdefault(topic, Counter()).update(words)
        return len(words)

    def predict(self, words: str | list[tuple[str, float]]) -> TopicResult:
        """words: plain text, or (word, confidence) pairs from the lip reader."""
        if isinstance(words, str):
            words = [(w, 1.0) for w in words.split()]
        weighted: Counter = Counter()
        for word, confidence in words:
            for w in content_words(word):
                weighted[w] += confidence
        vocab = set().union(*self.counts.values()) if self.counts else set()
        known = {w: c for w, c in weighted.items() if w in vocab}
        logp, gain = {}, {}
        for topic, counts in self.counts.items():
            total = sum(counts.values()) + self.smoothing * len(vocab)
            gain[topic] = {w: c * math.log((counts[w] + self.smoothing) / total) for w, c in known.items()}
            logp[topic] = sum(gain[topic].values())
        top = max(logp.values(), default=0.0)
        exp = {t: math.exp(v - top) for t, v in logp.items()}
        norm = sum(exp.values()) or 1.0
        ranked = sorted(((t, v / norm) for t, v in exp.items()), key=lambda x: -x[1])
        evidence = []
        if known and len(ranked) > 1:
            best, others = ranked[0][0], [t for t, _ in ranked[1:]]
            for w in known:
                margin = gain[best][w] - sum(gain[t][w] for t in others) / len(others)
                if margin > 0:
                    evidence.append((w, margin))
            evidence.sort(key=lambda x: -x[1])
        return TopicResult(ranked, evidence, sum(known.values()))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.counts, indent=1), "utf-8")

    @classmethod
    def load(cls, path: str | Path) -> TopicModel:
        model = cls()
        if Path(path).exists():
            model.counts = {t: Counter(c) for t, c in json.loads(Path(path).read_text("utf-8")).items()}
        return model

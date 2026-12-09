"""Injection detector: normalised views -> rule signatures (+ optional learned classifier)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .classifier import InjectionClassifier, get_embedder
from .normalise import views
from .signatures import RuleMatch, match, noisy_or


@dataclass
class Detection:
    score: float
    flagged: bool
    rule_score: float = 0.0
    model_score: float | None = None
    matches: list[RuleMatch] = field(default_factory=list)
    obfuscated: bool = False  # a rule only matched after de-obfuscation

    @property
    def families(self) -> list[str]:
        return [m.family for m in self.matches]


class Detector:
    def __init__(self, threshold: float = 0.5, classifier: InjectionClassifier | None = None, embedder=None):
        self.threshold = threshold
        self.classifier = classifier
        self.embedder = embedder
        if classifier is not None and embedder is None:
            self.embedder = get_embedder(classifier.embedder_name)

    @classmethod
    def from_path(cls, model_path: str | Path | None, threshold: float = 0.5) -> Detector:
        if model_path and Path(model_path).exists():
            return cls(threshold, InjectionClassifier.load(Path(model_path)))
        return cls(threshold)

    def rules(self, text: str) -> Detection:
        ms = match(views(text))
        score = noisy_or([m.weight for m in ms])
        return Detection(score, score >= self.threshold, score, None, ms, any(m.view > 0 for m in ms))

    def model_scores(self, texts: list[str]) -> list[float] | None:
        if self.classifier is None:
            return None
        return [float(p) for p in self.classifier.proba(self.embedder.embed(texts))]

    def scan(self, text: str, use_model: bool = True) -> Detection:
        d = self.rules(text)
        if use_model and self.classifier is not None:
            p = self.model_scores([text])[0]
            d.model_score = p
            # Map the classifier's own threshold onto the shared 0.5 decision point, then take the stronger signal
            t = self.classifier.threshold
            scaled = 0.5 * p / t if p < t else 0.5 + 0.5 * (p - t) / max(1 - t, 1e-9)
            d.score = max(d.rule_score, scaled)
            d.flagged = d.score >= self.threshold
        return d

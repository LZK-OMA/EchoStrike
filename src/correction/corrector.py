"""Apply unambiguous map-name corrections in positive enemy reports only."""
import hashlib
import json
import re
from pathlib import Path

import pypinyin

from src.nlu.parser import CallParser, DICTIONARY, report_spans
from .phonetics import distance, readings, syllables


_CLAUSE = re.compile(r"([^，,。.!！?？;；、:：…\r\n]+)([?!？！]*)")


class Corrector:
    def __init__(self, dictionary=DICTIONARY, *, max_distance=0.18, min_margin=0.10):
        if not 0 <= max_distance <= 1 or not 0 <= min_margin <= 1:
            raise ValueError("Correction thresholds must be between 0 and 1")
        self.parser = CallParser(dictionary)
        raw = Path(dictionary).read_bytes()
        entries = json.loads(raw.decode("utf-8-sig"))["locations"]
        self.targets = {e["id"]: (e["name"], readings(e)) for e in entries}
        if len(self.targets) < 2 or len(entries) != len(self.targets):
            raise ValueError("Need at least two distinct location IDs")
        self.config = dict(map=self.parser.map, dictionary_version=self.parser.version,
                           dictionary_sha256=hashlib.sha256(raw).hexdigest(),
                           pypinyin=pypinyin.__version__, rules="pinyin-v1",
                           max_distance=max_distance, min_margin=min_margin)

    def _rank(self, original):
        phones = syllables(original)
        choices = []
        for key, (name, variants) in self.targets.items():
            # Competing candidates must be different locations, not readings.
            cost, reading = min((distance(phones, variant), variant) for variant in variants)
            choices.append(dict(location=key, name=name, distance=round(cost, 6),
                                reading=" ".join(reading)))
        best, second = sorted(choices, key=lambda c: (c["distance"], c["location"]))[:2]
        margin = round(second["distance"] - best["distance"], 6)
        if best["distance"] > self.config["max_distance"]:
            reason = "too_far"
        elif margin <= 0 or margin < self.config["min_margin"]:
            reason = "ambiguous"
        else:
            reason = "report_match"
        return dict(original=original, syllables=" ".join(phones), best=best,
                    second=second, margin=margin, reason=reason)

    def correct(self, text):
        """Return corrected text and decisions. All offsets refer to raw text."""
        decisions, pieces = [], []
        cursor = 0
        for clause in _CLAUSE.finditer(text):
            if any(mark in clause[2] for mark in "?？"):
                continue
            for left, right in report_spans(clause[1]):
                start, end = clause.start() + left, clause.start() + right
                original = text[start:end]
                if self.parser.has_location(original):
                    continue
                decision = self._rank(original)
                replacement = decision["best"]["name"] if decision["reason"] == "report_match" else original
                decision.update(start=start, end=end, replacement=replacement)
                decisions.append(decision)
                pieces.extend((text[cursor:start], replacement))
                cursor = end
        pieces.append(text[cursor:])
        return "".join(pieces), decisions

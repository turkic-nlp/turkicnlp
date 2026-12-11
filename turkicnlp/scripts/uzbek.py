"""Internal adapters between Uzbek Latin (ö ğ ş ç) and pretrained model text.

Public input uses the toolkit alphabet, with sh interpreted as s + h.
Existing models and lexical resources keep their training spelling internally.
No component exposes an orthography option.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

# Apostrophe-like characters used for oʻ / gʻ and the tutuq belgisi.
APOSTROPHES = "'‘’ʻʼʹ`"
_APOS_CLASS = "[" + re.escape(APOSTROPHES) + "]"

_WORD_RE = re.compile(f"[^\\W\\d_]+(?:{_APOS_CLASS}[^\\W\\d_]+)*")

# Match once so the s + h produced from s'h is never converted again.
_MODEL_LETTERS = re.compile(f"s{_APOS_CLASS}h|[og]{_APOS_CLASS}|sh|ch", re.IGNORECASE)


def normalize(text: str) -> str:
    """Canonical Unicode for Uzbek Latin text in either orthography.

    NFC composition (``s`` + combining cedilla -> ``ş``) and the Romanian
    comma-below letter ``ș`` -> ``ş``, which keyboards often produce for ş.
    Apostrophes are left as they are.
    """
    text = unicodedata.normalize("NFC", text)
    return text.replace("ș", "ş").replace("Ș", "Ş")


def from_model(text: str) -> str:
    """Convert Uzbek Latin text from the 1995 to the 2026 alphabet.

    ``oʻ gʻ sh ch`` (any apostrophe variant) become ``ö ğ ş ç``; ``sʼh``
    (s + h) becomes ``sh``. Other apostrophes (tutuq belgisi) are kept.
    """
    def replace(match: re.Match) -> str:
        value = match.group()
        if len(value) == 3:  # s + apostrophe + h
            return value[0] + value[2]
        letter = {"o": "ö", "g": "ğ", "s": "ş", "c": "ç"}[value[0].lower()]
        return letter.upper() if value[0].isupper() else letter

    return _MODEL_LETTERS.sub(replace, normalize(text))


def to_model(text: str, apostrophe: str = "'") -> str:
    """Convert Uzbek Latin text from the 2026 to the 1995 alphabet.

    ``ö ğ ş ç`` become ``oʻ gʻ sh ch`` (written with *apostrophe*, ASCII by
    default as in the rest of the toolkit; pass ``"ʻ"`` for the official
    U+02BB). ``sh`` (s + h) becomes ``sʼh`` so that it is not read as ш.
    Words in capitals stay in capitals (``ŞAHAR`` -> ``SHAHAR``).
    """
    text = normalize(text)
    caps = _caps_positions(text)
    out: list[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        up = i in caps
        if ch in "sS" and i + 1 < n and text[i + 1] in "hH":
            out.append(ch + apostrophe)            # s + h -> sʼh
        elif ch in "şŞ":
            out.append("SH" if up else ("Sh" if ch == "Ş" else "sh"))
        elif ch in "çÇ":
            out.append("CH" if up else ("Ch" if ch == "Ç" else "ch"))
        elif ch in "öÖ":
            out.append(("O" if ch == "Ö" else "o") + apostrophe)
        elif ch in "ğĞ":
            out.append(("G" if ch == "Ğ" else "g") + apostrophe)
        else:
            out.append(ch)
    return "".join(out)


def is_latin_target(lang: Optional[str], script: Optional[str] = None) -> bool:
    """Whether a target given as code/name (+ script) is Uzbek in Latin script.

    Accepts ``uzb``, ``uzn``, ``uzb_Latn``, ``uzn_Latn``, ``uzb-Latn`` or the
    name ``Uzbek``; a ``Cyrl`` script (in the code or *script*) is not Latin.
    """
    if not lang:
        return False
    code = str(lang).replace("-", "_").lower()
    base, _, code_script = code.partition("_")
    if base not in ("uzb", "uzn", "uzbek"):
        return False
    scr = (script or code_script or "latn").lower()
    return scr == "latn"


def _caps_positions(text: str) -> set[int]:
    """Indices of characters inside all-caps words of two or more letters."""
    pos: set[int] = set()
    for m in _WORD_RE.finditer(text):
        w = m.group()
        letters = [c for c in w if c.isalpha()]
        if len(letters) >= 2 and all(c.isupper() for c in letters):
            pos.update(range(m.start(), m.end()))
    return pos


class ModelBridge:
    """Pipeline bridge for Uzbek: input text -> models' 1995 Latin spelling.

    *first* is an optional script transliterator applied before the spelling
    conversion (Cyrillic -> Latin). :meth:`reverse` maps model output back:
    to the input script, or to 2026 Latin spelling for Latin input.
    """

    def __init__(self, source, first=None) -> None:
        from turkicnlp.scripts import Script

        self.lang = "uzb"
        self.source = source
        self.target = Script.LATIN
        self._first = first

    def transliterate(self, text: str) -> str:
        if self._first is not None:
            return to_model(self._first.transliterate(text))
        return to_model(text)

    def reverse(self):
        from turkicnlp.scripts import Script
        from turkicnlp.scripts.transliterator import Transliterator

        if self.source == Script.LATIN:
            return _FromModel()
        return _FromModel(Transliterator("uzb", Script.LATIN, self.source))

    def __repr__(self) -> str:
        return f"ModelBridge(uzb {self.source} -> Latn 1995)"


class _FromModel:
    """1995 Latin -> 2026 Latin, with the transliterator interface."""

    def __init__(self, transliterator=None):
        self._transliterator = transliterator

    def transliterate(self, text: str) -> str:
        text = from_model(text)
        return self._transliterator.transliterate(text) if self._transliterator else text

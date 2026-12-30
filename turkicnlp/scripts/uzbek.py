"""Internal adapters between Uzbek Latin (ö ğ ş ç) and pretrained model text.

Output always uses the 2026 alphabet. Input may be written in either the
2026 alphabet or the 1995 one (oʻ gʻ sh ch): :func:`normalize` detects the
spelling and converts 1995 text, so ``shahar`` and ``şahar`` both mean ш.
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


# Letters that exist only in the 2026 alphabet.
_NEW_LETTERS = re.compile("[öÖğĞşŞçÇ]")
# Spellings that exist only in the 1995 alphabet: oʻ gʻ (any apostrophe
# variant, not s'h) and ch (Uzbek has no letter c on its own).
_OLD_MARKS = re.compile(f"[oOgG]{_APOS_CLASS}|[cC][hH]")
# 1995 sequences converted by normalize: s'h (s + h), oʻ, gʻ, ch, sh.
_LEGACY = re.compile(f"[sS]{_APOS_CLASS}[hH]|[oOgG]{_APOS_CLASS}|[cC][hH]|[sS][hH]")
# Word stems in which sh is s + h (Cyrillic сҳ) even in 1995 spelling written
# without the apostrophe: Ishoq (Исҳоқ), ashob (асҳоб), mushaf, ishol.
_S_H_STEMS = ("ishoq", "ashob", "mushaf", "ishol")
# Words for normalize: like _WORD_RE, but a final apostrophe stays in the word
# so that a word-final gʻ (togʻ, bogʻ) is seen.
_NORM_WORD_RE = re.compile(f"[^\\W\\d_]+(?:{_APOS_CLASS}[^\\W\\d_]*)*")


def _unicode(text: str) -> str:
    """NFC composition and the Romanian comma-below ș -> ş."""
    text = unicodedata.normalize("NFC", text)
    return text.replace("ș", "ş").replace("Ș", "Ş")


def normalize(text: str) -> str:
    """Canonical 2026 Uzbek Latin for text in either alphabet.

    Unicode is composed (``s`` + combining cedilla -> ``ş``; the Romanian
    ``ș`` -> ``ş``). Spellings that only the 1995 alphabet has are converted
    in every word: ``oʻ gʻ ch`` -> ``ö ğ ç`` and ``sʼh`` -> ``sh`` (s + h).

    ``sh`` is ambiguous (1995 ш, or s + h in 2026), so it is decided per word:
    ``ş`` if the word has other 1995 spellings, s + h if it has 2026 letters,
    otherwise by the text as a whole: 1995 unless 2026 letters outnumber 1995
    spellings. As s + h is rare (Ishoq, ashob), a few known stems keep it in
    1995 text too. Other apostrophes (tutuq belgisi) are left as they are.
    """
    text = _unicode(text)
    if not ("'" in text or any(a in text for a in APOSTROPHES)
            or "h" in text or "H" in text):
        return text
    new_count = len(_NEW_LETTERS.findall(text))
    old_count = len(_OLD_MARKS.findall(text))
    text_is_new = new_count > old_count

    def convert_word(match: re.Match) -> str:
        word = match.group()
        if _NEW_LETTERS.search(word):
            word_is_old = False
        elif _OLD_MARKS.search(word):
            word_is_old = True
        else:
            word_is_old = not text_is_new
        keep_s_h = not word_is_old or word.lower().startswith(_S_H_STEMS)

        def replace(m: re.Match) -> str:
            value = m.group()
            first = value[0]
            if len(value) == 3:                      # s + apostrophe + h
                return value[0] + value[2]
            if first in "sS":                        # sh
                if keep_s_h:
                    return value
                letter = "ş"
            else:
                letter = {"o": "ö", "g": "ğ", "c": "ç"}[first.lower()]
            return letter.upper() if first.isupper() else letter

        return _LEGACY.sub(replace, word)

    return _NORM_WORD_RE.sub(convert_word, text)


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

    return _MODEL_LETTERS.sub(replace, _unicode(text))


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


# ---------------------------------------------------------------------------
# ng: the sound ñ, or n + g?
# ---------------------------------------------------------------------------
# Uzbek writes both as ng (нг): dengiz "sea" has ñ, Özbekistonga "to Uzbekistan"
# is Özbekiston + ga. The Common Turkic Alphabet has a letter for the first one.

# Cyrillic words are compared in this one-to-one Latin form.
_NG_KEY = str.maketrans(
    "абвгдеёжзийклмнопрстуфхцчшъьэюяўқғҳ", "abvgdeojziyklmnoprstufxsçş''euaöqğh"
)
# Loanwords with n + g in the stem. Final -ing: common nouns of the news only,
# since native words end in ñ (mening, keling).
_NG_LOANS = re.compile(
    r"(?:angl(?:iya|ia|iy|ik|iç|o)|ingl[ie]|bangladeş|vengr|kongr|gangr|mangrov|ingred|angren"
    r"|lingv|bilingv|angidrid|ingibit|(?:men|lar|far)ingit|jahongir|[gx]onkong|hongkong"
    r"|[vw]aşingt|[vw]ellingt|livingst"
    r"|(?:mit|reyt|market|tren|monitor|xold|hold|park|liz|kast|brif|klir|konsalt|skrin"
    r"|sterl|vik|rom|şop|kemp|press|boks|kikboks|injinir)ing)"
)
# Stems with ñ before a vowel other than i.
_NG_NASAL = re.compile(
    r"(?:keng(?=a(?:y|ş|sh))|engak|singar(?=i|$)|jangar|jangal|jingal|çangal|çangar|ingala|mingaş"
    r"|mingo|mungay|jangov|jangu|rango$|tongot|ungur)"
)
# -gi "of (a time)": bugungi, keyingi, oldingi, ertangi, şunaqangi.
_NG_GI = re.compile(r"(?:[kg]un|tun|oldin|keyin|burun|ertan|naqan|qaçon)$")
# Letters and the private-use placeholders of the transliterator.
_NG_WORD = re.compile("(?:[^\\W\\d_]|[\ue000-\ue0ff])+")


def n_plus_g(word: str) -> list[int]:
    """Positions of the ``g`` of every ``ng`` (``нг``) in *word* that is n + g, not ñ.

    Before *a e o u* it is n + g (the endings *-ga -gan -gaça -guncha*, loans such
    as *Kongo*) except in a few stems (*kengaş*, *singari*). Before *i* it is ñ
    (*yangi*, *köngil*, *-ingiz*) except in *-gina*, *-gin* and the *-gi* of
    time words (*bugungi*). Elsewhere it is ñ (*mening*, *minglab*) except in
    loans (*kongress*, *ingliz*).

    >>> n_plus_g("özbekistonga"), n_plus_g("dengiz"), n_plus_g("бугунги")
    ([10], [], [5])
    """
    key = word.lower().translate(_NG_KEY)
    if len(key) != len(word):                        # İ and similar
        return []
    loan, nasal = _NG_LOANS.match(key), _NG_NASAL.match(key)
    found: list[int] = []
    i = key.find("ng")
    while i >= 0:
        rest = key[i + 2:]
        if loan and i < loan.end():
            split = True
        elif nasal and i < nasal.end():
            split = False
        elif rest[:1] in ("a", "e", "o", "u", "ö"):
            split = True
        elif rest[:1] == "i" and rest[1:2] != "z":
            split = rest.startswith("ina") or rest == "in" or bool(_NG_GI.search(key[: i + 1]))
        else:
            split = False
        if split:
            found.append(i + 1)
        i = key.find("ng", i + 2)
    return found


def mark_n_plus_g(text: str, lower: str, upper: str) -> str:
    """Replace the ``g`` / ``г`` of every n + g by *lower* or *upper* (by its case)."""
    def word(m: re.Match) -> str:
        w = m.group()
        positions = n_plus_g(w)
        if not positions:
            return w
        chars = list(w)
        for i in positions:
            chars[i] = upper if chars[i].isupper() else lower
        return "".join(chars)

    return _NG_WORD.sub(word, text)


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

"""One key for a name in any spelling, script and Turkic language.

``key("Тоқаев", "kaz") == key("Tokayev") == key("توقايەۋ", "uig")``, nearly always. The knowledge
base stores hashes of these keys, so a change here needs a new knowledge base: raise
:data:`KEY_VERSION` and build it again (``ner_linker/`` in turkic-nlp/media-analytics, from where
the functions come).
"""

from __future__ import annotations

import hashlib
import re

#: Version of :func:`key`; compared with the one in ``linker.json``.
KEY_VERSION = 1

_APOSTROPHES = "'’‘ʻʼ`´′"
# Latin: Turkish and Azerbaijani c = English j, ç = ch.
_LETTERS = str.maketrans({
    # Latin
    "c": "j", "ç": "c", "ş": "s", "ğ": "g", "ı": "i", "ö": "o", "ü": "u", "ə": "e", "ä": "e",
    "ý": "y", "ň": "n", "ñ": "n", "ž": "j", "q": "k", "x": "h", "w": "v", "â": "a", "î": "i",
    "û": "u", "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ń": "n", "ǵ": "g", "ê": "e",
    "ţ": "t", "ḥ": "h",
    # Cyrillic
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "s", "ч": "c", "ш": "s", "щ": "s",
    "ъ": "", "ы": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya", "ә": "e", "ғ": "g", "қ": "k",
    "ң": "n", "ө": "o", "ұ": "u", "ү": "u", "һ": "h", "і": "i", "җ": "j", "ҙ": "z", "ҫ": "s",
    "ҡ": "k", "ҕ": "g", "ҥ": "n", "ӱ": "u", "ӧ": "o", "ӈ": "n", "ӑ": "a", "ӗ": "e", "ӳ": "u",
    "ҳ": "h", "ў": "o", "ҷ": "j", "ј": "j", "ӣ": "i", "ӓ": "e", "ӹ": "i", "ҹ": "j", "ӌ": "j",
    # Uyghur and other Arabic letters
    "ا": "a", "ە": "e", "ب": "b", "پ": "p", "ت": "t", "ج": "j", "چ": "c", "خ": "h", "د": "d",
    "ر": "r", "ز": "z", "ژ": "j", "س": "s", "ش": "s", "غ": "g", "ف": "f", "ق": "k", "ك": "k",
    "ک": "k", "گ": "g", "ڭ": "n", "ل": "l", "م": "m", "ن": "n", "ھ": "h", "ه": "h", "و": "o",
    "ۇ": "u", "ۆ": "o", "ۈ": "u", "ۋ": "v", "ې": "e", "ى": "i", "ي": "y", "ی": "i", "ئ": "",
    "ع": "", "ح": "h", "ص": "s", "ط": "t", "ث": "s", "ذ": "z", "ض": "z", "ظ": "z", "آ": "a",
    "أ": "a", "إ": "i", "ء": "",
})
_UZBEK = re.compile(rf"([oOgG])[{_APOSTROPHES}]")
_WORDS = re.compile(r"[^\W_]+")
_Y_BEFORE_VOWEL = re.compile(r"y(?=[aeiou])")
_DOUBLE = re.compile(r"([a-z])\1+")
_ROMAN = re.compile(r"[ivx]{2,}")


def fold(text: str, lang: str = "") -> str:
    """Letters of all scripts as one small Latin alphabet."""
    text = text.replace("İ", "i").lower().replace("\u0307", "")
    if lang == "tuk":                       # Turkmen y is the vowel ı, ý the consonant
        text = text.replace("y", "ı")
    if lang in ("uzb", "kaa"):
        text = text.replace("sh", "ş").replace("ch", "ç")
    else:                                   # foreign names in Latin script
        text = text.replace("sh", "ş")
    return text.translate(_LETTERS)


def words(text: str, lang: str = "") -> list[str]:
    """Folded words. Hyphens and apostrophes separate; Uzbek oʻ and gʻ are letters."""
    if lang in ("uzb", "kaa"):
        text = _UZBEK.sub(r"\1", text)
    out = []
    for word in _WORDS.findall(text):
        folded = fold(word, lang)
        if word.isupper() and _ROMAN.fullmatch(folded):     # World War II is not World War I
            out.append(folded)
            continue
        folded = _DOUBLE.sub(r"\1", folded)                 # Anna / Ana, Hessen / Hesen
        folded = folded[:1] + _Y_BEFORE_VOWEL.sub("", folded[1:])       # Tokayev / Tokaev
        if folded:
            out.append(folded)
    return out


def key(text: str, lang: str = "") -> str:
    """Key of a name: its folded words."""
    return " ".join(words(text, lang))


def key_hash(k: str) -> int:
    """63-bit number of a key, as the knowledge base stores it."""
    return int.from_bytes(hashlib.blake2b(k.encode(), digest_size=8).digest(), "big") >> 1


def _any(*alternatives: str) -> str:
    return "(?:" + "|".join(alternatives).replace("V", "[aeiou]") + ")?"


# Endings in folded letters: plural, possessive, case, -ki, copula. V = any vowel, so that all
# variants of vowel harmony are covered.
_CASE = _any(
    "nVn", "dVn", "tVn", "Vn", "n", "nVng", "Vng", "nVg",       # genitive
    "V", "yV", "nV", "gV", "kV", "hV",                          # accusative, dative
    "n?[dtlz]V", "r[dt]V", "n?[dtlnz]Vn", "r[dt]Vn", "tVnVn",   # locative, ablative
    "l[ae]", "yl[ae]", "[bmp][ae]n", "[bmp]Vlen", "bVlVn", "cV", "sVz", "gaca", "kaca",
)
SUFFIX = re.compile(
    _any("[ldtnz]V[rz]", "s[ae]m") + _any("s?V", "V?m", "V?n", "V?mVz", "V?nVz", "lVrV") + _CASE
    + _any("[dt]?V?[gk]V", "lVk?", "dVr", "tVr", "nVkV") + _CASE + "$"
)


def stems(k: str, least: int = 3) -> list[tuple[str, int]]:
    """Keys that an inflected name can come from, with the number of letters taken off.

    The endings of the last word are removed step by step, the key itself comes first:

    >>> [x for x, _ in stems("ankaraga")][:3]
    ['ankaraga', 'ankarag', 'ankara']
    """
    head, _, last = k.rpartition(" ")
    out = [(k, 0)]
    for n in range(1, min(10, len(last) - least + 1)):
        if SUFFIX.match(last[-n:]):
            out.append(((head + " " if head else "") + last[:-n], n))
    return out

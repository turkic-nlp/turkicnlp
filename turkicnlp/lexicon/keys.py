"""Look-up keys and grammatical tags of the TurkicLex files.

:func:`fold_key` is used twice: when the lexicon files are built and when a word is
looked up. Changing it means rebuilding the files (raise :data:`KEY_VERSION`).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Optional

#: Version of :func:`fold_key`; stored in the lexicon files and checked when they are opened.
KEY_VERSION = 1

# Languages whose Latin alphabet pairs dotless I/ı with dotted İ/i.
DOTLESS_I_LANGS = frozenset({"tur", "aze", "crh", "gag", "tat", "kaz", "ota", "klj"})

_APOSTROPHES = "’‘ʼʻʹ`´ˊˋ′ʽ"
_TABLE = str.maketrans({
    **{a: "'" for a in _APOSTROPHES},
    "‐": " ", "‑": " ", "–": " ", "—": " ", "-": " ", "_": " ",
    "\u0300": None, "\u0301": None,                             # stress marks
    "\u200b": None, "\u200d": None, "\u200e": None, "\u200f": None, "\ufeff": None,
    "ـ": None,                                                  # tatweel
})
_CHUVASH = str.maketrans("ăĕçÿ", "ӑӗҫӳ")                        # Latin look-alikes
# Old Turkic: the transcriptions of different editions
_OLD_TURKIC = str.maketrans({"q": "k", "ɣ": "g", "γ": "g", "ġ": "g", "ğ": "g", "č": "ç", "š": "ş", "ñ": "ŋ", "ï": "ı", "ḳ": "k"})
_UZBEK = re.compile("s'h|[og]'|sh|ch")
_UZBEK_LETTERS = {"s'h": "ş", "o'": "ö", "g'": "ğ", "sh": "ş", "ch": "ç"}


def fold_key(text: str, lang: Optional[str] = None) -> str:
    """Look-up key of a word: spellings that count as the same word get the same key.

    Lower case (with the Turkic I/ı and İ/i rule), one kind of apostrophe, hyphen as space,
    no stress marks, ``ё`` as ``е``. Uzbek has one key for both Latin alphabets
    (``shahar`` and ``şahar``).

    >>> fold_key("Iğdır", "tur"), fold_key("Oʻzbekiston", "uzb"), fold_key("Özbekiston", "uzb")
    ('ığdır', 'özbekiston', 'özbekiston')
    """
    if not text.isascii():
        text = unicodedata.normalize("NFC", text).replace("İ", "i")
    if lang in DOTLESS_I_LANGS and "I" in text:
        text = text.replace("I", "ı")
    text = text.lower().translate(_TABLE)
    if "ё" in text:
        text = text.replace("ё", "е")
    if lang == "uzb":
        text = _UZBEK.sub(lambda m: _UZBEK_LETTERS[m.group()], text.replace("ș", "ş"))
    elif lang == "chv":
        text = text.translate(_CHUVASH)
    elif lang == "otk":
        text = text.translate(_OLD_TURKIC)
    if " " in text:
        suffix = text[:1] == " " and len(text) > 2          # -da: an affix, not the word da
        text = " ".join(text.split())
        if suffix:
            text = "-" + text
    return text


# --- grammatical tags of the forms -> UD features ----------------------------------------

_CASES = {
    "nominative": "Nom", "genitive": "Gen", "dative": "Dat", "accusative": "Acc", "locative": "Loc",
    "ablative": "Abl", "instrumental": "Ins", "equative": "Equ",
    "NOM": "Nom", "GEN": "Gen", "DAT": "Dat", "ACC": "Acc", "LOC": "Loc", "ABL": "Abl", "INS": "Ins",
    "COM": "Com", "PRT": "Par", "COMPV": "Cmp", "EQTV": "Equ",
}
_WORDS = {
    "conditional": "Mood=Cnd", "COND": "Mood=Cnd", "imperative": "Mood=Imp", "IMP": "Mood=Imp",
    "optative": "Mood=Opt", "OPT": "Mood=Opt", "necessitative": "Mood=Nec", "OBLIG": "Mood=Nec",
    "indicative": "Mood=Ind", "IND": "Mood=Ind",
    "future": "Tense=Fut", "FUT": "Tense=Fut", "past": "Tense=Past", "PST": "Tense=Past",
    "present": "Tense=Pres", "PRS": "Tense=Pres", "aorist": "Aspect=Hab", "progressive": "Aspect=Prog",
    "continuative": "Aspect=Prog", "PROG": "Aspect=Prog", "perfect": "Aspect=Perf", "PRF": "Aspect=Perf",
    "evidential": "Evident=Nfh", "inferential": "Evident=Nfh", "NFIN": "VerbForm=Inf",
    "negative": "Polarity=Neg", "NEG": "Polarity=Neg",
    "participle": "VerbForm=Part", "V.PTCP": "VerbForm=Part", "converb": "VerbForm=Conv", "V.CVB": "VerbForm=Conv",
    "adverbial": "VerbForm=Conv", "infinitive": "VerbForm=Inf", "gerund": "VerbForm=Vnoun",
    "noun-from-verb": "VerbForm=Vnoun", "V.MSDR": "VerbForm=Vnoun",
    "comparative": "Degree=Cmp", "CMPR": "Degree=Cmp", "superlative": "Degree=Sup", "SPRL": "Degree=Sup",
}
_PSS = re.compile(r"PSS([123])([SP])")
_ORDINALS = {"first-person": "1", "second-person": "2", "third-person": "3", "1": "1", "2": "2", "3": "3"}


def ud_features(tags: Iterable[str], upos: Optional[str] = None) -> str:
    """UD features for the tag sets of one word form.

    A form can have several tag sets from different dictionaries (``dative|plural``,
    ``N;DAT;PL``); the one that says most is used. Only features that the tags state are
    returned: a plain ``singular`` or an unknown tag gives no guess about the rest.

    >>> ud_features(["dative|plural", "plural"], "NOUN")
    'Case=Dat|Number=Plur'
    >>> ud_features(["N;ABL;SG;PSS1S"], "NOUN")
    'Case=Abl|Number=Sing|Number[psor]=Sing|Person[psor]=1'
    """
    best: dict[str, str] = {}
    for tag_set in tags:
        if not tag_set or "error-unrecognized-form" in tag_set or tag_set.startswith("freq="):
            continue
        parts = re.split(r"[|;]", tag_set)
        feats: dict[str, str] = {}
        verbal = upos in ("VERB", "AUX")
        nominal = upos in ("NOUN", "PROPN", "ADJ", "PRON", "NUM")
        possessive = "possessive" in parts or any(p.startswith("possessed-") for p in parts)
        number = "Plur" if ("plural" in parts or "PL" in parts) else (
            "Sing" if ("singular" in parts or "SG" in parts) else None)
        for p in parts:
            m = _PSS.fullmatch(p)
            if m:
                feats["Person[psor]"] = m.group(1)
                feats["Number[psor]"] = "Sing" if m.group(2) == "S" else "Plur"
            elif p in _CASES and not verbal:
                feats["Case"] = _CASES[p]
            elif p == "possessed-single":
                feats["Number"] = "Sing"
            elif p == "possessed-many":
                feats["Number"] = "Plur"
            elif p in _WORDS and not (nominal and _WORDS[p].split("=")[0] in ("Tense", "Aspect", "Mood")):
                k, v = _WORDS[p].split("=")
                feats.setdefault(k, v)
            elif p in _ORDINALS:
                if possessive and not verbal:
                    feats["Person[psor]"] = _ORDINALS[p]
                elif verbal:
                    feats["Person"] = _ORDINALS[p]
        if number:
            if possessive and not verbal:
                # wiktionary tables: the number of the owner; possessed-single/-many is the word's own
                if "Person[psor]" in feats:
                    feats["Number[psor]"] = number
            else:
                feats.setdefault("Number", number)
        if len(feats) > len(best):
            best = feats
    return "|".join(f"{k}={v}" for k, v in sorted(best.items(), key=lambda x: x[0].lower())) or "_"

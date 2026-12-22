"""Suffix rules that lead an unlisted word form to an entry.

No dictionary lists every form of a word. For words that no file lists, the suffixes of the
language (``resources/morpheme_rules.json``, shared with the morpheme tokenizer) are taken
off in the order plural - possessive - case for nouns and negation - tense - person for
verbs. A result counts only if the lexicon has the remaining stem with that part of speech.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from turkicnlp.lexicon.keys import fold_key

_RULES = Path(__file__).resolve().parent.parent / "resources" / "morpheme_rules.json"
_CASE = {"acc": "Acc", "dat": "Dat", "loc": "Loc", "abl": "Abl", "gen": "Gen", "ins": "Ins", "equ": "Equ"}
_POSS = {
    "px1sg": ("Sing", "1"), "px2sg": ("Sing", "2"), "px2sg_frm": ("Sing", "2"), "px3sg": ("Sing", "3"),
    "px3sp": ("Sing", "3"), "px1pl": ("Plur", "1"), "px2pl": ("Plur", "2"),
}
_TENSE = ("past", "evid", "aor", "aor2", "pres", "fut", "prog", "cond", "opt", "intent", "neces", "hab", "presump",
          "gna_perf", "gna_impf")
_PARTICIPLES = ("prc_perf", "prc_impf", "prc_fut", "ger", "ger_past", "inf")
_NEGATIVE = ("neg_aor", "neg_pres")
_PERSON = ("p1sg", "p2sg", "p3sg", "p1pl", "p2pl", "p3pl")
_VOICELESS_BEFORE_VOWEL = {"б": "п", "г": "к", "ғ": "қ", "d": "t", "b": "p", "c": "ç", "ğ": "k", "g": "k", "ҙ": "ҫ",
                           "в": "п", "гъ": "къ", "ǵ": "q", "غ": "ق", "گ": "ك", "ب": "پ"}


@lru_cache(maxsize=1)
def _all_rules() -> dict:
    return json.loads(_RULES.read_text(encoding="utf-8")).get("languages", {})


@lru_cache(maxsize=None)
def _tables(lang: str) -> dict[str, tuple[str, ...]]:
    """key -> allomorphs, longest first, in look-up spelling."""
    data = _all_rules().get(lang, {})
    out = {}
    for section in ("noun_suffixes", "verb_suffixes"):
        for key, rule in data.get(section, {}).items():
            forms = {fold_key(f, lang) for c in rule.get("conditions", []) for f in c["forms"].values() if f}
            out[key] = tuple(sorted(forms - {""}, key=len, reverse=True))
    return out


def _strip(word: str, keys, tables, optional=True):
    """(rest, key) for every suffix of ``keys`` the word can end in; also (word, None)."""
    if optional:
        yield word, None
    for k in keys:
        for form in tables.get(k, ()):
            if word.endswith(form) and len(word) - len(form) >= 2:
                yield word[: -len(form)], k


def _nominal(word: str, tables):
    """(stem, features) without plural, possessive and case suffixes."""
    for a, case in _strip(word, _CASE, tables):
        for n in ((a, a[:-1]) if case and a[-1:] in "нnن" and len(a) > 3 else (a,)):        # pronominal n: evi-n-de
            for b, poss in _strip(n, _POSS, tables):
                if n is not a and not (poss or "").startswith("px3"):
                    continue
                for c, plural in _strip(b, ("pl",), tables):
                    feats = {}
                    if case:
                        feats["Case"] = _CASE[case]
                    if plural:
                        feats["Number"] = "Plur"
                    if poss:
                        feats["Number[psor]"], feats["Person[psor]"] = _POSS[poss]
                    yield c, feats


def candidates(word: str, lang: str) -> list[tuple[str, str, dict[str, str]]]:
    """(stem, ``N`` or ``V``, features) for a look-up key, the longest stems first."""
    tables = _tables(lang)
    if not tables or len(word) < 4 or " " in word:
        return []
    found: dict[tuple[str, str], dict] = {}

    def add(stem: str, kind: str, feats: dict) -> None:
        if len(stem) < 2 or stem == word and kind == "N":
            return
        found.setdefault((stem, kind), feats)
        hard = _VOICELESS_BEFORE_VOWEL.get(stem[-1])
        if hard and stem != word:
            found.setdefault((stem[:-1] + hard, kind), feats)

    word_ = word.replace("'", "") if "'" in word[2:] else word       # Ankara'da
    for stem, feats in _nominal(word_, tables):
        add(stem, "N", feats)

    def verb(rest: str, feats: dict) -> None:
        for stem, neg in _strip(rest, ("neg",), tables):
            add(stem, "V", {**feats, "Polarity": "Neg"} if neg else feats)

    for a, person in _strip(word_, _PERSON, tables):
        for b, tense in _strip(a, _TENSE + _NEGATIVE, tables, optional=False):
            feats = {"Polarity": "Neg"} if tense in _NEGATIVE else {}
            if tense in ("past", "evid"):
                feats["Tense"] = "Past"
            elif tense == "fut":
                feats["Tense"] = "Fut"
            elif tense == "cond":
                feats["Mood"] = "Cnd"
            verb(b, feats)
    for a, feats in list(_nominal(word_, tables)):
        for b, part in _strip(a, _PARTICIPLES, tables, optional=False):
            form = "Vnoun" if part in ("ger", "inf") else "Part"
            verb(b, {**feats, "VerbForm": form})
    return sorted(((s, k, f) for (s, k), f in found.items()), key=lambda x: -len(x[0]))

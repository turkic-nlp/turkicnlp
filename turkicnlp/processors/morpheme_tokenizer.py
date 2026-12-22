"""MorphemeTokenizer — hybrid rule-based morpheme segmentation for Turkic languages.

Segments inflected Turkic words into labelled surface morphemes:

    >>> tok = MorphemeTokenizer(lang="kaz")
    >>> tok.load()
    >>> tok.segment("үйлеріңіздегілерден").segments
    ['үй', 'лер', 'іңіз', 'де', 'гі', 'лер', 'ден']

Design (see :meth:`MorphemeTokenizer.segment`):

1. **Analyses** come from the Apertium HFST transducer (lemma + ordered tags,
   up to 12 readings) when it is installed for the language, and from the
   multilingual Glot500 morph model (lemma, UPOS, UD features) when available.
   The TurkicLex lexicon adds the lemmas and features of its listed forms for
   words that neither explains, and the words that derivations are built on.
   Any one of the three is enough.
2. **Segmentation is rule-based**: the lemma fixes the stem boundary; each tag
   or UD feature is mapped to a suffix slot whose surface allomorph is found
   with the per-language suffix tables (``resources/morpheme_rules.json``),
   vowel-harmony / consonant-alternation rules and relaxed variant matching;
   leftover material is segmented greedily.
3. **Selection**: the Apertium reading that leaves the fewest unexplained
   segments wins (ties broken by agreement with the neural POS/stem and the
   transducer's ranking); the neural analysis is used when no transducer
   reading explains the word as well.  Derivational suffixes are then split
   off the stem when the remaining base is a word the transducer knows.
"""

from __future__ import annotations

import json
import os
import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from turkicnlp.models.document import Document

logger = logging.getLogger(__name__)


# Languages whose Latin alphabet pairs dotless I/ı with dotted İ/i (Turkish,
# Azerbaijani, Crimean Tatar, Gagauz, Tatar Zamanälif, Kazakh 2021 Latin,
# Ottoman transcription, Khalaj).  Uzbek, Turkmen and Karakalpak Latin have no
# ı, so their capital I is an ordinary i.  Kept in sync with
# ``multilingual_morph_model.DOTLESS_I_LANGS``.
_DOTLESS_I_LANGS = frozenset({"tur", "aze", "crh", "gag", "tat", "kaz", "ota", "klj"})


def _turkic_lower(text: str, lang: Optional[str] = None) -> str:
    """Lowercase with Turkic I/İ awareness.

    ``İ`` → ``i`` always (Python's ``str.lower()`` would add a combining dot).
    ``I`` → ``ı`` only for languages with a dotless ı in their alphabet
    (:data:`_DOTLESS_I_LANGS`; also when *lang* is None, the Turkish
    convention), otherwise ``I`` → ``i``.
    """
    dotless = lang is None or lang in _DOTLESS_I_LANGS
    result = []
    for ch in text:
        if ch == "I":
            result.append("ı" if dotless else "i")
        elif ch == "\u0130":  # İ
            result.append("i")
        else:
            result.append(ch.lower())
    return "".join(result)


# ═══════════════════════════════════════════════════════════════════════════
# Phonological classification
# ═══════════════════════════════════════════════════════════════════════════

# --- Cyrillic character classes (Kazakh, Kyrgyz, Tatar, Bashkir, etc.) ---

_CY_BACK_V = set("аоұыуАОҰЫУӑӐ")
_CY_FRONT_V = set("еөүіэЕӨҮІЭĕĔӳӲ")
_CY_VOWELS = _CY_BACK_V | _CY_FRONT_V
# Liquid sonorants — trigger л-initial suffix allomorphs
_CY_SONORANTS = set("рлйРЛЙ")
# Nasals — trigger д-initial (or н-initial for ablative)
_CY_NASALS = set("мнңМНҢ")
# Voiced obstruents
_CY_VOICED_OBS = set("бвгғджзБВГҒДЖЗ")
# Voiceless obstruents — trigger т-initial / қ-initial
_CY_VOICELESS = set("пфкқтсшщцчхПФКҚТСШЩЦЧХ")

# --- Latin character classes (Turkish, Azerbaijani, Turkmen, Uzbek, etc.) ---

_LA_BACK_V = set("aıouAIOUāĀ")
_LA_FRONT_V = set("eiöüEİÖÜəƏ")
_LA_VOWELS = _LA_BACK_V | _LA_FRONT_V
_LA_SONORANTS = set("rlyRLY")
_LA_NASALS = set("mnMNñÑňŇŋŊ")
_LA_VOICED_OBS = set("bdgğjvzBDGĞJVZ")
_LA_VOICELESS = set("çfhkpstşÇFHKPSTŞ")

# --- Arabic script character classes (Uyghur) ---
# Minimal set — Arabic script segmentation is less reliable
_AR_BACK_V = set("اوۇ")
_AR_FRONT_V = set("ەېۆۈ")
_AR_VOWELS = _AR_BACK_V | _AR_FRONT_V


class _Phonology:
    """Phonological context for suffix allomorph selection."""

    __slots__ = ("back_vowels", "front_vowels", "vowels",
                 "sonorants", "nasals", "voiced", "voiceless", "lang")

    def __init__(self, script: str, lang: Optional[str] = None):
        # language code, used for Turkic-aware lowercasing (dotless ı)
        self.lang = lang
        if script == "Cyrl":
            self.back_vowels = _CY_BACK_V
            self.front_vowels = _CY_FRONT_V
            self.vowels = _CY_VOWELS
            self.sonorants = _CY_SONORANTS
            self.nasals = _CY_NASALS
            self.voiced = _CY_VOICED_OBS | _CY_NASALS
            self.voiceless = _CY_VOICELESS
        elif script == "Latn":
            self.back_vowels = _LA_BACK_V
            self.front_vowels = _LA_FRONT_V
            self.vowels = _LA_VOWELS
            self.sonorants = _LA_SONORANTS
            self.nasals = _LA_NASALS
            self.voiced = _LA_VOICED_OBS | _LA_NASALS
            self.voiceless = _LA_VOICELESS
        elif script == "Arab":
            self.back_vowels = _AR_BACK_V
            self.front_vowels = _AR_FRONT_V
            self.vowels = _AR_VOWELS | {"ى", "ي"}
            self.sonorants = set("رلي")
            self.nasals = set("منڭ")
            self.voiced = set("بدگغجزژۋ") | self.nasals
            self.voiceless = set("پتكقچسشخفھ")
        else:
            # Fallback to Cyrillic rules
            self.back_vowels = _CY_BACK_V
            self.front_vowels = _CY_FRONT_V
            self.vowels = _CY_VOWELS
            self.sonorants = _CY_SONORANTS
            self.nasals = _CY_NASALS
            self.voiced = _CY_VOICED_OBS | _CY_NASALS
            self.voiceless = _CY_VOICELESS


def _get_harmony(text: str, phon: _Phonology) -> str:
    """Determine vowel harmony (back/front) from the last vowel in *text*."""
    for ch in reversed(text):
        if ch in phon.back_vowels:
            return "B"
        if ch in phon.front_vowels:
            return "F"
    return "B"  # default: back


def _get_harmony4(text: str, phon: _Phonology) -> str:
    """4-way harmony: BU (back-unrounded), FU (front-unrounded),
    BR (back-rounded), FR (front-rounded).

    Used by Turkish for certain suffixes (accusative, possessive, etc.).
    """
    _ROUND_CY = set("оөұүОӨҰҮ")
    _ROUND_LA = set("oöuüOÖUÜ")
    for ch in reversed(text):
        if ch in phon.back_vowels:
            if ch in _ROUND_CY or ch in _ROUND_LA:
                return "BR"
            return "BU"
        if ch in phon.front_vowels:
            if ch in _ROUND_CY or ch in _ROUND_LA:
                return "FR"
            return "FU"
    return "BU"


def _char_class(ch: str, phon: _Phonology) -> str:
    """Classify the final character: V(owel), S(onorant), N(asal), D(voiced), T(voiceless)."""
    if ch in phon.vowels:
        return "V"
    if ch in phon.sonorants:
        return "S"
    if ch in phon.nasals:
        return "N"
    if ch in phon.voiced:
        return "D"
    if ch in phon.voiceless:
        return "T"
    return "T"  # default: treat unknown as voiceless


# ═══════════════════════════════════════════════════════════════════════════
# Suffix allomorph tables — loaded from morpheme_rules.json
# ═══════════════════════════════════════════════════════════════════════════
#
# All language-specific suffix tables live in turkicnlp/resources/morpheme_rules.json.
# They are loaded once at module import time and converted to the internal format:
#   tag -> list of (condition_chars, forms_tuple)
# condition_chars: string of character classes that trigger this allomorph.
#   V = vowel, S = sonorant, N = nasal, D = voiced obstruent, T = voiceless
# forms_tuple: (back, front) for 2-way or (BU, FU, BR, FR) for 4-way harmony.
# First matching condition wins.
#
# To regenerate morpheme_rules.json from Wiktionary + manual tables, run:
#   PYTHONPATH=. python scripts/extract_suffix_rules.py

_MORPHEME_RULES_PATH = Path(__file__).resolve().parent.parent / "resources" / "morpheme_rules.json"
_JSON_RULES_CACHE: dict | None = None


def _load_json_rules() -> dict:
    """Load morpheme rules from JSON file (cached)."""
    global _JSON_RULES_CACHE
    if _JSON_RULES_CACHE is not None:
        return _JSON_RULES_CACHE
    if _MORPHEME_RULES_PATH.exists():
        with open(_MORPHEME_RULES_PATH, encoding="utf-8") as f:
            _JSON_RULES_CACHE = json.load(f)
        logger.debug("Loaded morpheme rules from %s", _MORPHEME_RULES_PATH)
    else:
        _JSON_RULES_CACHE = {"languages": {}}
        logger.warning("No morpheme_rules.json found at %s", _MORPHEME_RULES_PATH)
    return _JSON_RULES_CACHE


def _json_conditions_to_entries(conditions: list[dict]) -> list[tuple[str, tuple]]:
    """Convert JSON condition format to the internal (context, forms_tuple) format.

    JSON format: [{"context": "VSND", "forms": {"B": "da", "F": "de"}}]
    Internal:    [("VSND", ("da", "de"))]  or  [("VSND", ("ı", "i", "u", "ü"))]
    """
    entries = []
    for cond in conditions:
        ctx = cond["context"]
        forms = cond["forms"]
        if "BU" in forms:
            # 4-way harmony
            t = (forms.get("BU", ""), forms.get("FU", ""),
                 forms.get("BR", ""), forms.get("FR", ""))
        else:
            # 2-way harmony
            t = (forms.get("B", ""), forms.get("F", ""))
        entries.append((ctx, t))
    return entries


def _build_suffix_map_from_json() -> dict[str, tuple[dict, str]]:
    """Build the (suffix_table, script) map for all languages from JSON."""
    rules = _load_json_rules()
    result = {}

    for lang_code, lang_data in rules.get("languages", {}).items():
        script = lang_data.get("script", "Latn")
        suffix_table: dict[str, list[tuple[str, tuple]]] = {}

        for section in ("noun_suffixes", "verb_suffixes"):
            for key, rule_data in lang_data.get(section, {}).items():
                conditions = rule_data.get("conditions", [])
                if conditions:
                    entries = _json_conditions_to_entries(conditions)
                    if entries:
                        suffix_table[key] = entries

        result[lang_code] = (suffix_table, script)

    return result


# Build the suffix map at module load time
_LANG_SUFFIX_MAP: dict[str, tuple[dict, str]] = _build_suffix_map_from_json()


# Consonant alternation rules — also stored in JSON but keep accessible
def _build_stem_alternations() -> dict[str, dict[str, str]]:
    """Extract stem alternation rules from JSON."""
    rules = _load_json_rules()
    result = {}
    for lang_code, lang_data in rules.get("languages", {}).items():
        alt = lang_data.get("stem_alternations", {})
        if alt:
            result[lang_code] = alt
    return result


_STEM_ALTERNATIONS: dict[str, dict[str, str]] = _build_stem_alternations()


# Provide access to individual language tables for test imports
def _get_suffix_table(lang: str) -> dict:
    """Get the suffix table for a language."""
    table, _ = _LANG_SUFFIX_MAP.get(lang, ({}, "Latn"))
    return table


_KAZ_SUFFIXES = _get_suffix_table("kaz")
_TUR_SUFFIXES = _get_suffix_table("tur")

# ═══════════════════════════════════════════════════════════════════════════
# Apertium tag → suffix key mapping
# ═══════════════════════════════════════════════════════════════════════════

# Apertium tags that correspond to morpheme slots (ordered by suffix position)
_APT_TAG_TO_KEY: dict[str, str] = {
    # Number
    "pl": "pl",
    # Possessive
    "px1sg": "px1sg", "px2sg": "px2sg", "px3sg": "px3sg", "px3sp": "px3sp",
    "px1pl": "px1pl", "px2pl": "px2pl", "px3pl": "px3pl",
    "px2sg_frm": "px2sg_frm",
    # Case
    "nom": "nom", "acc": "acc", "dat": "dat", "loc": "loc",
    "abl": "abl", "gen": "gen", "ins": "ins", "equ": "equ",
    # Derivation
    "subst": "subst", "attr": "attr",
    "ly": "ly", "siz": "siz", "lyk": "lyk", "shi": "shi",
    # Verb voice
    "pass": "pass", "caus": "caus", "coop": "coop",
    # Negation
    "neg": "neg",
    # Tense / mood
    "past": "past", "pres": "pres", "fut": "fut", "aor": "aor",
    "evid": "evid", "imp": "imp", "opt": "opt", "cond": "cond",
    "neces": "neces",
    # Person-number agreement (verb)
    "p1": "p1sg", "p2": "p2sg", "p3": "p3sg",
    # Converbs / participles
    "gna_perf": "gna_perf", "gna_impf": "gna_impf",
    "prc_perf": "prc_perf", "prc_impf": "prc_impf", "prc_fut": "prc_fut",
    # Non-finite
    "inf": "inf", "ger": "ger", "ger_past": "ger_past",
    # Copula / question
    "cop": "cop", "qst": "qst",
    # Tags emitted by the Apertium transducers that were previously unmapped
    "ifi": "past", "pii": "past",                      # definite past (Kipchak/Oghuz), Sakha past
    "prog": "prog",
    "fut2": "fut", "pros": "fut",                       # Tatar -ачак, Kumyk prospective
    "aor2": "aor", "aorp": "aor",
    "gna_cond": "cond", "gna_cnd": "cond", "prc_cond": "cond", "pcond": "cond",
    "gna_past": "gna_perf",                            # Tuvan -гаш
    "gpr_past": "prc_perf", "gpr_nfh": "prc_perf", "gpr_perf": "prc_perf",
    "gpr_pres": "prc_impf", "gpr_rsub": "prc_impf", "gpr_rsub4": "prc_impf",
    "gpr_aor": "prc_impf", "prc1": "prc_impf",
    # future participles are mostly used as finite futures (Oghuz -acak/-jak)
    "gpr_fut": "fut", "gpr_fut2": "fut", "gpr_fut3": "fut",
    "ger_impf": "prc_impf", "ger5": "prc_impf", "ger1": "ger",
    "ger_fut": "fut", "ger_fut2": "fut", "ger_fut3": "fut", "ger_pot": "fut",
    "ger_pabs": "evid", "ger_nfh": "evid", "ger_aor": "aor", "ger_abst": "ger",
    "ger_pros": "prc_fut", "ger_hab": "prc_impf",
}

# Morphosyntactic/lexical tags with no surface morpheme of their own
_APT_NONMORPHEMIC_TAGS = {
    "iv", "tv", "TD", "guess", "ant", "m", "f", "mf", "top", "cog", "org", "al", "err_orth", "barb",
    "pers", "dem", "itg", "ref", "recip", "advl", "emph", "mod_ass", "mod", "ideo", "postadv",
    "par", "all", "abil", "sp", "pl_sg", "ind", "attr_cop",
}

# Tags to skip (POS tags, features that don't correspond to a surface morpheme)
_APT_SKIP_TAGS = {
    "n", "v", "adj", "adv", "np", "prn", "det", "post", "cnjcoo", "cnjsub",
    "cnjadv", "part", "ij", "abbr", "num", "vaux",
    "sg",  # singular is usually zero-marked
    "nom",  # nominative is zero-marked
    "ind",  # indicative mood — no surface morpheme
}


# ═══════════════════════════════════════════════════════════════════════════
# UD feature → suffix key mapping (for neural-only fallback)
# ═══════════════════════════════════════════════════════════════════════════

# UD features that correspond to morpheme slots.
# Order matters: this defines the canonical suffix ordering for reconstruction.
# Each entry is (required_features, suffix_key).
# required_features is a frozenset — ALL features must be present in feat_set.
_UD_NOUN_SUFFIX_ORDER: list[tuple[frozenset[str], str]] = [
    (frozenset({"Number=Plur"}), "pl"),
    # Possessive — each requires multiple features ([psor] variants)
    (frozenset({"Number[psor]=Sing", "Person[psor]=1"}), "px1sg"),
    (frozenset({"Number[psor]=Sing", "Person[psor]=2"}), "px2sg"),
    (frozenset({"Number[psor]=Sing", "Person[psor]=3"}), "px3sg"),
    (frozenset({"Number[psor]=Plur", "Person[psor]=1"}), "px1pl"),
    (frozenset({"Number[psor]=Plur", "Person[psor]=2"}), "px2pl"),
    (frozenset({"Number[psor]=Plur", "Person[psor]=3"}), "px3pl"),
    # Possessive — neural model sometimes uses plain Person= for nouns
    # Try plural possessor first (longer form matches first)
    (frozenset({"Person=1", "Poss=Yes"}), "px1pl"),
    (frozenset({"Person=2", "Poss=Yes"}), "px2pl"),
    (frozenset({"Person=3", "Poss=Yes"}), "px3pl"),
    (frozenset({"Person=1", "Poss=Yes"}), "px1sg"),
    (frozenset({"Person=2", "Poss=Yes"}), "px2sg"),
    (frozenset({"Person=3", "Poss=Yes"}), "px3sg"),
    # Possessive — neural model sometimes uses just Person= (no Poss=Yes)
    (frozenset({"Person=1", "Number=Sing"}), "px1sg"),
    (frozenset({"Person=2", "Number=Sing"}), "px2sg"),
    (frozenset({"Person=3", "Number=Sing"}), "px3sg"),
    # Case
    (frozenset({"Case=Acc"}), "acc"),
    (frozenset({"Case=Dat"}), "dat"),
    (frozenset({"Case=Loc"}), "loc"),
    (frozenset({"Case=Abl"}), "abl"),
    (frozenset({"Case=Gen"}), "gen"),
    (frozenset({"Case=Ins"}), "ins"),
    (frozenset({"Case=Equ"}), "equ"),
]

_UD_VERB_SUFFIX_ORDER: list[tuple[frozenset[str], str]] = [
    (frozenset({"Voice=Pass"}), "pass"),
    (frozenset({"Voice=Cau"}), "caus"),
    (frozenset({"Voice=Rcp"}), "coop"),
    # Compound neg+tense entries (must precede individual neg/tense)
    # Aorist: UD writes it Aspect=Hab|Tense=Pres (older analyses: Tense=Aor)
    (frozenset({"Polarity=Neg", "Aspect=Hab"}), "neg_aor"),
    (frozenset({"Polarity=Neg", "Tense=Pres"}), "neg_pres"),
    (frozenset({"Polarity=Neg", "Tense=Aor"}), "neg_aor"),
    (frozenset({"Polarity=Neg", "Aspect=Prog"}), "neg_prog"),
    (frozenset({"Polarity=Neg"}), "neg"),
    (frozenset({"VerbForm=Conv"}), "gna_perf"),
    (frozenset({"VerbForm=Part"}), "prc_perf"),
    (frozenset({"VerbForm=Inf"}), "inf"),
    (frozenset({"VerbForm=Ger"}), "ger"),
    (frozenset({"Aspect=Hab"}), "aor"),
    (frozenset({"Aspect=Prog"}), "prog"),
    (frozenset({"Tense=Past"}), "past"),
    (frozenset({"Tense=Pres"}), "pres"),
    (frozenset({"Tense=Fut"}), "fut"),
    (frozenset({"Tense=Aor"}), "aor"),
    (frozenset({"Aspect=Perf"}), "evid"),
    (frozenset({"Evidentiality=Fh"}), "evid"),
    (frozenset({"Mood=Imp"}), "imp"),
    (frozenset({"Mood=Opt"}), "opt"),
    (frozenset({"Mood=Cnd"}), "cond"),
    (frozenset({"Mood=Nec"}), "neces"),
    (frozenset({"Person=1", "Number=Plur"}), "p1pl"),
    (frozenset({"Person=2", "Number=Plur"}), "p2pl"),
    (frozenset({"Person=3", "Number=Plur"}), "p3pl"),
    (frozenset({"Person=1", "Number=Sing"}), "p1sg"),
    (frozenset({"Person=2", "Number=Sing"}), "p2sg"),
    (frozenset({"Person=3"}), "p3sg"),  # fallback for 3rd person
    (frozenset({"Person=1"}), "p1sg"),  # fallback when Number missing
    (frozenset({"Person=2"}), "p2sg"),  # fallback when Number missing
    # Plural after participle (substantivized: оқығандар)
    (frozenset({"Number=Plur"}), "pl"),
]


# ═══════════════════════════════════════════════════════════════════════════
# Consonant alternation rules (stem-final devoicing reversal)
# ═══════════════════════════════════════════════════════════════════════════

_DEFAULT_STEM_ALTERNATIONS: dict[str, dict[str, str]] = {
    "tur": {"p": "b", "ç": "c", "t": "d", "k": "ğ"},
    "aze": {"p": "b", "ç": "c", "t": "d", "k": "y"},
    "tuk": {"p": "b", "ç": "c", "t": "d", "k": "g"},
    "crh": {"p": "b", "ç": "c", "t": "d", "k": "g"},
    "gag": {"p": "b", "ç": "c", "t": "d", "k": "g"},
    "kaz": {"п": "б", "к": "г", "қ": "ғ"},
    "kir": {"п": "б", "к": "г"},
    "tat": {"п": "б", "к": "г"},
    "bak": {"п": "б", "к": "г"},
    "uzb": {"p": "b", "k": "g"},
}
# JSON rules (morpheme_rules.json) override the defaults instead of being discarded
_STEM_ALTERNATIONS = {
    lang: {**_DEFAULT_STEM_ALTERNATIONS.get(lang, {}), **_build_stem_alternations().get(lang, {})}
    for lang in set(_DEFAULT_STEM_ALTERNATIONS) | set(_build_stem_alternations())
}


# ═══════════════════════════════════════════════════════════════════════════
# Segmentation result
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class Morpheme:
    """A single morpheme in a segmented word."""
    surface: str
    label: str  # e.g., "STEM", "PLUR", "ACC", "DAT", "POSS.1SG", etc.


@dataclass
class SegmentationResult:
    """Result of morpheme segmentation for a single word."""
    word: str
    morphemes: list[Morpheme]
    source: str  # "hfst", "hybrid", "neural", "lexicon", "none", "skip"

    @property
    def segments(self) -> list[str]:
        """Surface forms only."""
        return [m.surface for m in self.morphemes]

    @property
    def labeled(self) -> list[tuple[str, str]]:
        """(surface, label) pairs."""
        return [(m.surface, m.label) for m in self.morphemes]


# Pretty labels for Apertium tags
_TAG_LABELS: dict[str, str] = {
    "pl": "PLUR", "px1sg": "POSS.1SG", "px2sg": "POSS.2SG",
    "px2sg_frm": "POSS.2SG.FRM", "px3sg": "POSS.3SG", "px3sp": "POSS.3SG",
    "px1pl": "POSS.1PL", "px2pl": "POSS.2PL", "px3pl": "POSS.3PL",
    "acc": "ACC", "dat": "DAT", "loc": "LOC", "abl": "ABL",
    "gen": "GEN", "ins": "INS", "equ": "EQU",
    "subst": "SUBST", "attr": "ATTR", "ly": "ADJ", "siz": "PRIV",
    "lyk": "NMLZ", "shi": "AGT",
    "neg": "NEG", "pass": "PASS", "caus": "CAUS", "coop": "RECIP",
    "neg_aor": "NEG.AOR", "neg_pres": "NEG.PRS", "neg_prog": "NEG.PROG",
    "prog": "PROG",
    "past": "PST", "pres": "PRS", "fut": "FUT", "aor": "AOR",
    "evid": "EVID", "imp": "IMP", "opt": "OPT", "cond": "COND",
    "neces": "NEC",
    "prc_pres": "PTCP.PRS",
    "p1sg": "1SG", "p2sg": "2SG", "p3sg": "3SG",
    "p1pl": "1PL", "p2pl": "2PL", "p3pl": "3PL",
    "gna_perf": "CVB.PRF", "gna_impf": "CVB.IPFV",
    "prc_perf": "PTCP.PST", "prc_impf": "PTCP.IPFV", "prc_fut": "PTCP.FUT",
    "inf": "INF", "ger": "GER", "ger_past": "GER.PST",
    "cop": "COP", "qst": "Q",
}

# Tuvan analytic person pronouns (space-separated after verb form)
_TUVAN_PERSON: dict[str, str] = {
    "мен": "1SG", "сен": "2SG", "ол": "3SG",
    "бис": "1PL", "силер": "2PL", "олар": "3PL",
}


def _normalize_labels(
    morphemes: list[Morpheme],
    upos: str,
    feats: str,
) -> list[Morpheme]:
    """Post-process morpheme labels for accuracy.

    Fixes:
    - Noun possessive labels → verb person labels (POSS.1SG → 1SG)
    - PLUR → 3PL after tense markers in verbs
    - Fused tense+person: PST → PST.3SG when 3sg is implied
    - EVID → PTCP.PST when VerbForm=Part in features
    - ``?`` labels after apostrophe → proper case labels from features
    """
    if len(morphemes) <= 1:
        return morphemes

    feat_set = set(feats.split("|")) if feats and feats != "_" else set()
    is_verb = upos in ("VERB", "AUX")

    result = list(morphemes)

    if is_verb:
        _N2V = {
            "POSS.1SG": "1SG", "POSS.2SG": "2SG", "POSS.3SG": "3SG",
            "POSS.1PL": "1PL", "POSS.2PL": "2PL", "POSS.3PL": "3PL",
            "POSS.2SG.FRM": "2SG.FRM",
        }
        has_tense = False
        has_neg = False
        has_compound_neg_tense = False  # NEG.AOR, NEG.PRS, etc.
        for i, m in enumerate(result):
            if m.label == "STEM":
                continue
            if m.label in ("NEG", "NEG.AOR", "NEG.PRS", "NEG.PROG"):
                has_neg = True
            if m.label in ("NEG.AOR", "NEG.PRS", "NEG.PROG"):
                has_compound_neg_tense = True
            if m.label in (
                "PST", "PRS", "AOR", "FUT", "EVID", "PROG",
                "NEG.AOR", "NEG.PRS", "NEG.PROG",
                "PTCP.PST", "PTCP.PRS", "PTCP.FUT",
                "CVB.PRF", "CVB.IPFV", "GER", "GER.PST",
            ):
                has_tense = True
            if m.label in _N2V:
                result[i] = Morpheme(surface=m.surface, label=_N2V[m.label])
            elif m.label == "PLUR" and has_tense:
                result[i] = Morpheme(surface=m.surface, label="3PL")
            elif m.label == "ACC":
                if has_compound_neg_tense:
                    # After NEG.AOR/NEG.PRS, ACC-shaped suffix is person 3SG
                    result[i] = Morpheme(surface=m.surface, label="3SG")
                elif has_neg and not has_tense:
                    # After NEG alone (no tense yet), ACC is PST
                    result[i] = Morpheme(surface=m.surface, label="PST")
                    has_tense = True
                elif has_tense:
                    result[i] = Morpheme(surface=m.surface, label="3SG")
            elif m.label == "INS" and (has_tense or has_neg):
                # INS after tense/neg marker in verb context is likely 1SG
                result[i] = Morpheme(surface=m.surface, label="1SG")

        # Fused tense+3SG: when features indicate 3sg and no separate person suffix
        has_person_suffix = any(
            m.label in ("1SG", "2SG", "3SG", "1PL", "2PL", "3PL")
            for m in result if m.label != "STEM"
        )
        if not has_person_suffix:
            last = result[-1]
            if "Person=3" in feat_set and "Number=Plur" not in feat_set:
                if last.label in ("PST", "PRS", "AOR"):
                    result[-1] = Morpheme(surface=last.surface, label=f"{last.label}.3SG")
            elif "Number=Sing" in feat_set and "Person=3" not in feat_set:
                if last.label in ("PST", "PRS", "AOR"):
                    result[-1] = Morpheme(surface=last.surface, label=f"{last.label}.3SG")

        # EVID → PTCP.PST heuristics
        if "VerbForm=Part" in feat_set:
            for i, m in enumerate(result):
                if m.label in ("EVID", "EVID.3SG"):
                    result[i] = Morpheme(surface=m.surface, label="PTCP.PST")
        else:
            for i, m in enumerate(result):
                if m.label in ("EVID", "EVID.3SG"):
                    if i + 1 < len(result):
                        # EVID followed by person/number suffix → PTCP.PST
                        next_label = result[i + 1].label
                        if next_label in ("PLUR", "3PL", "1SG", "2SG", "1PL", "2PL"):
                            result[i] = Morpheme(surface=m.surface, label="PTCP.PST")
                            if next_label == "3PL":
                                result[i + 1] = Morpheme(
                                    surface=result[i + 1].surface, label="PLUR"
                                )
                    elif m.label in ("EVID", "EVID.3SG"):
                        # Standalone EVID at end with no person suffix
                        # → likely PTCP.PST (participle used attributively/nominally)
                        result[i] = Morpheme(surface=m.surface, label="PTCP.PST")

    # Apostrophe suffix labels: identify from UD features
    for i, m in enumerate(result):
        if m.label == "?" and m.surface and m.surface[0] in ("'", "\u2019"):
            for feat, label in (
                ("Case=Dat", "DAT"), ("Case=Loc", "LOC"), ("Case=Abl", "ABL"),
                ("Case=Gen", "GEN"), ("Case=Acc", "ACC"), ("Case=Ins", "INS"),
            ):
                if feat in feat_set:
                    result[i] = Morpheme(surface=m.surface, label=label)
                    break

    # Fix greedy label misassignments using UD features
    # Case label at the end of a noun should match the UD Case feature
    if not is_verb and len(result) > 1:
        last = result[-1]
        _CASE_LABELS = {"ACC", "DAT", "LOC", "ABL", "GEN", "INS", "EQU",
                        "POSS.1SG", "POSS.2SG", "POSS.3SG",
                        "POSS.1PL", "POSS.2PL", "POSS.3PL", "COND"}
        if last.label in _CASE_LABELS:
            # Check if a different case is indicated by features
            for feat, label in (
                ("Case=Gen", "GEN"), ("Case=Dat", "DAT"), ("Case=Loc", "LOC"),
                ("Case=Abl", "ABL"), ("Case=Acc", "ACC"), ("Case=Ins", "INS"),
            ):
                if feat in feat_set and last.label != label:
                    # The greedy matched the wrong label — fix it
                    result[-1] = Morpheme(surface=last.surface, label=label)
                    break

    return result


# ═══════════════════════════════════════════════════════════════════════════
# Core segmentation algorithm
# ═══════════════════════════════════════════════════════════════════════════


def _resolve_allomorph(
    tag: str,
    preceding_text: str,
    suffix_table: dict,
    phon: _Phonology,
) -> Optional[str]:
    """Look up the correct allomorph for a suffix tag given phonological context."""
    entries = suffix_table.get(tag)
    if not entries:
        return None

    last_char = preceding_text[-1] if preceding_text else ""
    cc = _char_class(last_char, phon)

    for condition_str, forms in entries:
        if cc in condition_str:
            if len(forms) == 2:
                # 2-way harmony
                h = _get_harmony(preceding_text, phon)
                return forms[0] if h == "B" else forms[1]
            elif len(forms) == 4:
                # 4-way harmony
                h4 = _get_harmony4(preceding_text, phon)
                idx = {"BU": 0, "FU": 1, "BR": 2, "FR": 3}[h4]
                return forms[idx]
    return None


def _best_matching_allomorph(
    key: str,
    remaining: str,
    preceding: str,
    suffix_table: dict,
    phon: _Phonology,
) -> Optional[str]:
    """Find the longest matching allomorph for a suffix key against remaining text.

    Unlike ``_resolve_allomorph`` which returns the first phonologically-correct
    allomorph, this tries ALL condition entries and returns the longest form that
    actually matches the start of *remaining*.  This handles cases where a suffix
    has both short (м) and long (мын) allomorphs for the same phonological context.
    """
    entries = suffix_table.get(key)
    if not entries:
        return None

    last_char = preceding[-1] if preceding else ""
    cc = _char_class(last_char, phon)
    remaining_lower = _turkic_lower(remaining, phon.lang)

    candidates: list[str] = []
    for condition_str, forms in entries:
        if cc not in condition_str:
            continue
        if len(forms) == 2:
            h = _get_harmony(preceding, phon)
            form = forms[0] if h == "B" else forms[1]
        elif len(forms) == 4:
            h4 = _get_harmony4(preceding, phon)
            idx = {"BU": 0, "FU": 1, "BR": 2, "FR": 3}[h4]
            form = forms[idx]
        else:
            continue
        if form and remaining_lower.startswith(_turkic_lower(form, phon.lang)):
            candidates.append(remaining[:len(form)])

    if candidates:
        return max(candidates, key=len)
    return None


def _hfst_pos_to_upos(pos: str) -> str:
    """Map Apertium POS tag to UD UPOS."""
    return {"v": "VERB", "vaux": "AUX", "n": "NOUN", "np": "PROPN",
            "adj": "ADJ", "adv": "ADV", "prn": "PRON", "det": "DET", "num": "NUM",
            "post": "ADP", "cnjcoo": "CCONJ", "cnjsub": "SCONJ", "cnjadv": "ADV",
            "ij": "INTJ", "part": "PART", "cop": "AUX"}.get(pos, "")


def _strip_infinitive(lemma: str, lang: str) -> str:
    """Strip infinitive suffix from a verb lemma to get the bare stem.

    Turkic infinitive endings by branch:
    - Oghuz (tur, aze, tuk, gag): -mak/-mek, -maq/-mək, -maa/-mää
    - Karluk (uzb): -moq
    - Kipchak (kaz, kir, tat, bak, kum, crh, nog, krc): -у/-ю/-ү, -уу/-үү, -ыу/-еү
    - Siberian (sah, kjh, tyv, alt): -ар/-ер/-ыр/-ир (sometimes)
    - Chuvash: -ма/-ме
    """
    ll = _turkic_lower(lemma, lang)
    # Try longest endings first
    _INF_SUFFIXES = [
        "maq", "mək", "mak", "mek", "moq",  # Oghuz, Karluk (Latin)
        "maa", "mää",  # Gagauz
        "макъ", "мекъ",  # Kumyk
        "уу", "үү", "ыу", "еү",  # Kyrgyz, Bashkir long infinitives
    ]
    _INF_SUFFIXES_SHORT = [
        "у", "ү", "ю",  # Kazakh, Tatar, etc.
    ]
    for suf in _INF_SUFFIXES:
        if ll.endswith(suf) and len(ll) > len(suf):
            return lemma[:len(lemma) - len(suf)]
    for suf in _INF_SUFFIXES_SHORT:
        if ll.endswith(suf) and len(ll) > len(suf) + 1:
            return lemma[:len(lemma) - len(suf)]
    return lemma


_APOSTROPHE_SUFFIX_LANGS = {"tur", "aze", "gag", "crh", "tuk", "ota"}


def _find_stem_boundary(
    surface: str, lemma: str, lang: str, upos: str = "", lemma_is_stem: bool = False,
    extend_linking_vowel: bool = True,
) -> int:
    """Find where the stem ends in the surface form.

    Returns the character index where suffixes begin.  Handles:
    0. Apostrophe boundary (Turkish proper nouns)
    1. Verb lemma normalization (strip infinitive)
    2. Exact prefix match (most common)
    3. Consonant alternation at stem boundary (kitap→kitab-)
    4. Fallback: longest common prefix
    """
    # 0. Apostrophe boundary (Turkish proper nouns: İstanbul'da). In Uzbek
    #    (o', g') and Karakalpak the apostrophe is part of a letter.  Suffixes
    #    follow the LAST apostrophe: a name may contain one itself (Kur'an'ı).
    if lang in _APOSTROPHE_SUFFIX_LANGS:
        apos_pos = max(surface.rfind("'"), surface.rfind("\u2019"))
        if 0 < apos_pos < len(surface) - 1:
            return apos_pos

    # 1. For verbs, strip infinitive ending to get bare stem
    #    (Apertium lemmas already are bare stems)
    if upos in ("VERB", "AUX") and not lemma_is_stem:
        lemma = _strip_infinitive(lemma, lang)

    surface_lower = _turkic_lower(surface, lang)
    lemma_lower = _turkic_lower(lemma, lang)

    # 1b. Handle negative verb lemmas: neural model sometimes returns the
    # negative form as the lemma (e.g., жазбай, білме, bilmir).
    # Try stripping known negative morphemes if the positive root matches the surface.
    if upos in ("VERB", "AUX") and not lemma_is_stem:
        _NEG_ENDINGS = [
            # Sorted longest first to avoid partial matches
            "маст", "мест", "meýar", "meýär",  # Chuvash, Turkmen neg.pres
            "бай", "бей", "пай", "пей",  # Kipchak neg.aor
            "бас", "бес", "пас", "пес",  # Altai neg.aor
            "май", "мей", "мәй", "мый",  # Kipchak neg variants
            "may", "mey",  # Latin neg
            "маз", "мез", "maz", "məz",  # Oghuz neg.aor
            "мір", "мир", "mir", "mır",  # Azerbaijani neg.prog
            "meer",  # Gagauz neg.pres
            "ма", "ме", "мо", "мө",  # Cyrillic neg
            "ma", "me", "mo", "mö", "mə",  # Latin neg
        ]
        for neg in _NEG_ENDINGS:
            if (lemma_lower.endswith(neg) and len(lemma_lower) > len(neg)
                    and surface_lower.startswith(lemma_lower[:len(lemma_lower) - len(neg)])):
                lemma = lemma[:len(lemma) - len(neg)]
                lemma_lower = _turkic_lower(lemma, lang)
                break

    # 2. Exact prefix match
    if surface_lower.startswith(lemma_lower):
        stem_len = len(lemma)
        # 2b. Kipchak vowel stem extension: when infinitive -у/-ү is stripped,
        # the underlying root vowel (ы/і) may appear in the surface form.
        # E.g., оқу→оқ but surface оқы-ған has root оқы-.
        if (upos in ("VERB", "AUX")
                and not lemma_is_stem and extend_linking_vowel
                and stem_len < len(surface) - 1
                and lemma_lower
                and lemma_lower[-1] not in (_CY_VOWELS | _LA_VOWELS)):
            next_ch = surface_lower[stem_len]
            # Only extend for epenthetic linking vowels (ы/і), not full vowels (а/е)
            if next_ch in ("ы", "і", "ı"):
                after_ch = surface_lower[stem_len + 1] if stem_len + 1 < len(surface) else ""
                if after_ch and after_ch not in (_CY_VOWELS | _LA_VOWELS):
                    stem_len += 1
        return stem_len

    # 3. Try with consonant alternation
    alternations = _STEM_ALTERNATIONS.get(lang, {})
    if lemma_lower and lemma_lower[-1] in alternations:
        voiced_stem = lemma[:-1] + alternations[lemma_lower[-1]]
        if surface_lower.startswith(_turkic_lower(voiced_stem, lang)):
            return len(voiced_stem)

    # 4. Longest common prefix
    lcp = 0
    for i, (a, b) in enumerate(zip(surface_lower, lemma_lower)):
        if a == b:
            lcp = i + 1
        else:
            break

    # Ensure at least 1 character as stem
    return max(lcp, 1)


def _segment_by_tags(
    surface: str,
    stem_end: int,
    tags: list[str],
    suffix_table: dict,
    phon: _Phonology,
    script: str = "Cyrl",
    allowed_keys: Optional[set[str]] = None,
) -> list[Morpheme]:
    """Segment the suffix chain using an ordered list of (normalised) Apertium tags.

    Each tag is matched to its surface allomorph (relaxed matching, see
    :func:`_match_key`); tags without a surface form are skipped.  Leftover
    material is segmented with suffixes allowed for the word's part of speech.
    """
    stem = surface[:stem_end]
    remaining = surface[stem_end:]
    morphemes = [Morpheme(surface=stem, label="STEM")]
    preceding = stem

    apos = ""
    if remaining[:1] in ("'", "\u2019"):
        apos, remaining = remaining[0], remaining[1:]

    for tag in tags:
        if not remaining:
            break
        if tag in _APT_SKIP_TAGS:
            continue
        key = _APT_TAG_TO_KEY.get(tag) or _TAG_TO_KEY_EXTRA.get(tag)
        if not key:
            continue
        matched = _match_key(key, remaining, preceding, suffix_table, phon, script)
        if matched:
            morphemes.append(Morpheme(surface=apos + matched,
                                      label=_TAG_LABELS.get(key, key.upper())))
            apos = ""
            preceding += matched
            remaining = remaining[len(matched):]

    if remaining:
        morphemes.extend(_greedy_segment_remainder(
            apos + remaining, preceding, suffix_table, phon, allowed_keys))
    elif apos:
        morphemes.append(Morpheme(surface=apos, label="?"))
    return morphemes


def _greedy_segment_remainder(
    remaining: str,
    preceding: str,
    suffix_table: dict,
    phon: _Phonology,
    allowed_keys: Optional[set[str]] = None,
) -> list[Morpheme]:
    """Greedily segment leftover suffix material using all known allomorphs."""
    morphemes: list[Morpheme] = []

    # Minimum suffix length to prevent single-char over-segmentation
    # (e.g., -мын split into м+ы+н). Allow 1-char only if it's the final morpheme
    # or if the key is a known tense marker (pres: а/е/a).
    MIN_SUFFIX_LEN = 2

    # Known 1-char person suffixes that are valid as word-final morphemes
    _VALID_1CHAR = set("мнкрпmntk")

    # Keys that are allowed to have 1-char matches even with leftover
    _ALLOW_1CHAR_KEYS = {"pres", "aor", "dat", "loc"}

    # Handle apostrophe prefix: strip it and re-add to matched surface
    apos_prefix = ""
    if remaining and remaining[0] in ("'", "\u2019"):
        apos_prefix = remaining[0]
        remaining = remaining[1:]

    while remaining:
        best_match = ""
        best_key = ""

        for key, entries in suffix_table.items():
            if allowed_keys is not None and key not in allowed_keys:
                continue
            for _, forms in entries:
                for f in forms:
                    if not f:
                        continue
                    f_len = len(f)
                    leftover_len = len(remaining) - f_len
                    # Skip if match is too short (unless it consumes everything
                    # or key is a known short-form suffix like pres)
                    if f_len < MIN_SUFFIX_LEN and leftover_len > 0:
                        if key not in _ALLOW_1CHAR_KEYS:
                            continue
                    # Skip if match would leave a 1-char remainder
                    # UNLESS that char is a known word-final person suffix
                    if leftover_len == 1:
                        leftover_ch = _turkic_lower(remaining[-1], phon.lang)
                        if leftover_ch not in _VALID_1CHAR:
                            continue
                    if (_turkic_lower(remaining, phon.lang).startswith(
                            _turkic_lower(f, phon.lang))
                            and f_len > len(best_match)):
                        best_match = remaining[:f_len]
                        best_key = key

        if best_match:
            surface_form = apos_prefix + best_match
            apos_prefix = ""  # only prepend to first match
            morphemes.append(Morpheme(
                surface=surface_form,
                label=_TAG_LABELS.get(best_key, best_key.upper()),
            ))
            preceding = preceding + best_match
            remaining = remaining[len(best_match):]
        else:
            # Can't match — treat rest as a single unknown morpheme
            surface_form = apos_prefix + remaining
            apos_prefix = ""
            morphemes.append(Morpheme(surface=surface_form, label="?"))
            break

    return morphemes


def _segment_by_ud_features(
    surface: str,
    stem_end: int,
    upos: str,
    feats: str,
    suffix_table: dict,
    phon: _Phonology,
    script: str = "Cyrl",
    allowed_keys: Optional[set[str]] = None,
) -> list[Morpheme]:
    """Segment using UD features (neural model output).

    Converts UD features to an ordered suffix sequence, then uses
    the same allomorph matching logic.
    """
    stem = surface[:stem_end]
    remaining = surface[stem_end:]
    morphemes = [Morpheme(surface=stem, label="STEM")]
    preceding = stem

    if not feats or feats == "_":
        if remaining:
            morphemes.extend(_greedy_segment_remainder(
                remaining, preceding, suffix_table, phon, allowed_keys))
        return morphemes

    feat_set = set(feats.split("|"))

    # Handle apostrophe prefix (Turkish proper nouns: İstanbul'da)
    apos_prefix = ""
    if remaining and remaining[0] in ("'", "\u2019"):
        apos_prefix = remaining[0]
        remaining = remaining[1:]

    # Choose suffix order based on POS
    if upos in ("VERB", "AUX"):
        order = _UD_VERB_SUFFIX_ORDER
    else:
        order = _UD_NOUN_SUFFIX_ORDER

    consumed_keys: set[str] = set()

    for required_feats, key in order:
        if not remaining:
            break
        if key in consumed_keys:
            continue
        # All features in the required set must be present
        if required_feats <= feat_set:
            # Use _best_matching_allomorph for longest match
            matched = _match_key(
                key, remaining, preceding, suffix_table, phon, script,
            )
            if matched:
                surface_form = apos_prefix + matched
                apos_prefix = ""  # only prepend to first match
                morphemes.append(Morpheme(
                    surface=surface_form,
                    label=_TAG_LABELS.get(key, key.upper()),
                ))
                preceding = preceding + matched
                remaining = remaining[len(matched):]
                consumed_keys.add(key)
                # Mark compound suffix features as consumed to prevent
                # double-matching (e.g., neg_aor consumes both neg and aor)
                if key.startswith("neg_"):
                    consumed_keys.update(("neg", key.split("_", 1)[1]))

    # Greedy fallback for unmatched remainder
    if remaining:
        remaining_with_apos = apos_prefix + remaining
        morphemes.extend(_greedy_segment_remainder(
            remaining_with_apos, preceding, suffix_table, phon, allowed_keys))

    return morphemes



# ═══════════════════════════════════════════════════════════════════════════
# Relaxed allomorph matching, tag normalisation, POS-aware suffix sets
# ═══════════════════════════════════════════════════════════════════════════
#
# The extracted suffix tables are incomplete and sometimes attach a form to the
# wrong phonological context (e.g. Kazakh past -ты after voiced consonants, Turkish
# causative only -dır/-dir).  When an analyzer tells us WHICH morpheme to expect,
# we therefore also accept the regular Turkic alternants of the table forms:
# vowel-harmony variants and the usual alternations of the suffix-initial and
# suffix-final consonant.  The phonologically resolved form is still preferred.

_VOWEL_CLASSES: dict[str, list[set[str]]] = {
    "Latn": [set("aeäəoö"), set("ıiuüyo")],
    "Cyrl": [set("аеәоөэя"), set("ыіуүеөӑӗи")],
    "Arab": [set("اە"), set("ىۇۈۆو")],
}
_CONS_CLASSES: dict[str, list[set[str]]] = {
    "Latn": [set("ldtnz"), set("gkğq"), set("bpm"), set("cçşsj"), set("yň")],
    "Cyrl": [set("лдтнҙз"), set("гкғқҕх"), set("бпмв"), set("чшсжҫщһз"), set("йң")],
    "Arab": [set("لدتن"), set("گكغق"), set("بپم"), set("چشسج")],
}
_STRICT_CONS_CLASSES: dict[str, list[set[str]]] = {
    "Latn": [set("dt"), set("gkğ"), set("cç"), set("bp")],
    "Cyrl": [set("дтлҙ"), set("гк"), set("ғқ"), set("бп")],
    "Arab": [set("دت"), set("گك"), set("غق"), set("بپ")],
}
_BUFFER_CONSONANTS: dict[str, tuple[str, ...]] = {
    "Latn": ("y", "n", "s", "ş"),
    "Cyrl": ("й", "н"),
    "Arab": ("ي", "ن"),
}
_VARIANT_CACHE: dict[tuple[str, str], frozenset[str]] = {}
_MAX_VARIANTS = 4096


def _class_of(ch: str, classes: list[set[str]]) -> Optional[set[str]]:
    for c in classes:
        if ch in c:
            return c
    return None


def _form_variants(form: str, script: str, strict: bool = False) -> frozenset[str]:
    """Regular alternants of a suffix form (vowel harmony + initial/final consonant).

    ``strict`` restricts consonant alternation to voicing pairs (used for
    derivational suffixes, where over-generation would split lexicalised stems).
    Expansion stops at ``_MAX_VARIANTS`` alternants; such incomplete sets are
    returned but not cached.
    """
    key = (form, script + ("/strict" if strict else ""))
    cached = _VARIANT_CACHE.get(key)
    if cached is not None:
        return cached
    vcls = _VOWEL_CLASSES.get(script, _VOWEL_CLASSES["Cyrl"])
    ccls = (_STRICT_CONS_CLASSES if strict else _CONS_CLASSES).get(script, _CONS_CLASSES["Cyrl"])
    options: list[set[str]] = []
    for i, ch in enumerate(form):
        lo = ch.lower()
        alt = _class_of(lo, vcls)
        if alt is None and (i == 0 or i == len(form) - 1):
            alt = _class_of(lo, ccls)
        options.append(alt if alt else {lo})
    variants = {""}
    complete = True
    for opt in options:
        variants = {v + o for v in variants for o in opt}
        if len(variants) > _MAX_VARIANTS:  # safety for long forms
            complete = False
            break
    result = frozenset(variants)
    if complete:
        _VARIANT_CACHE[key] = result
    return result


def _table_forms(key: str, suffix_table: dict) -> list[str]:
    forms: list[str] = []
    for _, fs in suffix_table.get(key, []):
        forms.extend(f for f in fs if f)
    return forms


def _match_key(
    key: str,
    remaining: str,
    preceding: str,
    suffix_table: dict,
    phon: _Phonology,
    script: str,
    relaxed: bool = True,
) -> Optional[str]:
    """Match suffix *key* at the start of *remaining*.

    Order of preference: (1) the phonologically resolved form (longest of the
    candidates for this context), (2) any form of the key in the table,
    (3) regular alternants of those forms, each optionally preceded by a buffer
    consonant after a vowel.  Returns the matched surface string or None.
    """
    lang = phon.lang
    rem = _turkic_lower(remaining, lang)
    exact = _best_matching_allomorph(key, remaining, preceding, suffix_table, phon)
    forms = _table_forms(key, suffix_table)
    cands = [_turkic_lower(f, lang) for f in forms if rem.startswith(_turkic_lower(f, lang))]
    if exact:
        cands.append(_turkic_lower(exact, lang))
    if not cands and relaxed:
        for f in forms:
            for v in _form_variants(_turkic_lower(f, lang), script):
                if v and rem.startswith(v):
                    cands.append(v)
    if not cands and relaxed and preceding and _turkic_lower(preceding[-1:], lang) in phon.vowels:
        for b in _BUFFER_CONSONANTS.get(script, ()):
            if rem.startswith(b):
                for f in forms:
                    for v in _form_variants(_turkic_lower(f, lang), script):
                        if v and rem[len(b):].startswith(v) and v[0] in phon.vowels:
                            cands.append(b + v)
    if not cands:
        return None
    best = max(cands, key=len)
    return remaining[:len(best)]


def _normalize_apertium_tags(tags: list[str]) -> list[str]:
    """Combine person+number (p1 + pl -> p1pl) and possessive+formal (px2sg + frm)."""
    out: list[str] = []
    i = 0
    while i < len(tags):
        t = tags[i]
        nxt = tags[i + 1] if i + 1 < len(tags) else ""
        if t in ("p1", "p2", "p3") and nxt in ("sg", "pl"):
            out.append(f"{t}{nxt}")
            i += 2
            continue
        if t == "frm" and out and out[-1] in ("px2sg", "px2pl", "p2sg", "p2pl"):
            out[-1] = "px2sg_frm" if out[-1].startswith("px") else "p2sg"
            i += 1
            continue
        if t not in _APT_NONMORPHEMIC_TAGS:
            out.append(t)
        i += 1
    return out


_TAG_TO_KEY_EXTRA = {
    "p1sg": "p1sg", "p2sg": "p2sg", "p3sg": "p3sg",
    "p1pl": "p1pl", "p2pl": "p2pl", "p3pl": "p3pl",
}

_NOUN_KEYS_EXTRA = {"cop", "qst", "subst", "attr"}
_VERB_KEYS_EXTRA = {"pl", "cop", "qst", "px1sg", "px2sg", "px3sg", "px1pl", "px2pl", "px3pl"}


def _section_keys(lang: str) -> tuple[set[str], set[str]]:
    rules = _load_json_rules().get("languages", {}).get(lang, {})
    noun = set(rules.get("noun_suffixes", {}))
    verb = set(rules.get("verb_suffixes", {}))
    return noun | _NOUN_KEYS_EXTRA, verb | _VERB_KEYS_EXTRA


_DERIV_VERB_KEYS = ("caus", "pass", "coop")
_DERIV_NOUN_KEYS = ("lyk", "shi", "siz", "ly")


def _upos_compatible(a: str, b: str) -> bool:
    groups = [{"NOUN", "PROPN"}, {"VERB", "AUX"}, {"ADJ"}, {"ADV"}, {"PRON", "DET"},
              {"CCONJ", "SCONJ"}, {"ADP"}, {"NUM"}, {"PART", "INTJ"}]
    if not a or not b or a == b:
        return True
    return any(a in g and b in g for g in groups)


# How the neural lemma breaks ties between transducer readings:
#   "unanalysed": only penalise whole-word readings when the neural lemma is shorter
#   "all":        prefer readings whose stem equals the neural stem
_STEM_AGREEMENT = os.environ.get("TURKICNLP_MORPH_STEM_AGREEMENT", "unanalysed")


def _n_unknown(morphemes: list[Morpheme]) -> int:
    return sum(1 for m in morphemes if m.label == "?")

# ═══════════════════════════════════════════════════════════════════════════
# MorphemeTokenizer — public API
# ═══════════════════════════════════════════════════════════════════════════


def _convert_suffix_table(table: dict, lang: str, src: str, tgt: str) -> Optional[dict]:
    """Transliterate all suffix forms of *table* from script *src* to *tgt*."""
    try:
        from turkicnlp.scripts import Script
        from turkicnlp.scripts.transliterator import Transliterator
        tr = Transliterator(lang, Script(src), Script(tgt))
    except (ValueError, KeyError):
        return None

    def conv(form: str) -> str:
        if not form:
            return form
        out = tr.transliterate(form)
        # suffixes are word-internal: drop the hamza seat added to word-initial vowels
        return out[1:] if tgt == "Arab" and out.startswith("ئ") else out

    return {
        key: [(ctx, tuple(conv(f) for f in forms)) for ctx, forms in entries]
        for key, entries in table.items()
    }


_BASE_CACHE_SIZE = 100_000


class MorphemeTokenizer:
    """Hybrid rule-based morpheme tokenizer for Turkic languages.

    Morphological analyses come from the Apertium HFST transducer (preferred
    when installed for the language) and the multilingual Glot500 neural morph
    model (fallback and tie-breaker); the actual morpheme boundaries are found
    by rule: suffix allomorph tables plus vowel-harmony and consonant
    alternation rules.  Works with either backend alone.  See the module
    docstring and :meth:`segment` for the selection strategy.

    Usage::

        tok = MorphemeTokenizer(lang="kaz")
        tok.load()
        result = tok.segment("үйлеріңіздегілерден")
        print(result.segments)
        # ['үй', 'лер', 'іңіз', 'де', 'гі', 'лер', 'ден']
        print(result.labeled)
        # [('үй', 'STEM'), ('лер', 'PLUR'), ('іңіз', 'POSS.2SG.FRM'), ...]

    Args:
        lang: ISO 639-3 code (one of :attr:`SUPPORTED_LANGS`).
        use_gpu: Run the neural model on GPU if available.
        script: Script of the input text (default: the language's primary script).
        cache_size: Maximum number of cached word segmentations.
        lexicon: ``None`` uses the installed TurkicLex layers and downloads the
            open one if there is none, ``False`` works without; also a
            :class:`turkicnlp.Lexicon` or a list of layers.
    """

    SUPPORTED_LANGS = list(_LANG_SUFFIX_MAP.keys())

    def __init__(
        self,
        lang: str,
        use_gpu: bool = False,
        script: Optional[str] = None,
        cache_size: int = 500_000,
        lexicon: object = None,
    ) -> None:
        if lang not in _LANG_SUFFIX_MAP:
            raise ValueError(
                f"Unsupported language '{lang}'. "
                f"Supported: {', '.join(sorted(_LANG_SUFFIX_MAP.keys()))}"
            )
        self.lang = lang
        self.use_gpu = use_gpu
        self._suffix_table, default_script = _LANG_SUFFIX_MAP[lang]
        # Suffix tables are stored in one script; if the language's primary
        # TurkicNLP script differs (Uyghur: tables in Cyrillic, text in Arabic),
        # convert the tables with the TurkicNLP transliterator.
        if script is None:
            try:
                from turkicnlp.scripts import get_script_config
                primary = str(get_script_config(lang).primary)
            except ValueError:
                primary = default_script
            if primary != default_script:
                converted = _convert_suffix_table(self._suffix_table, lang, default_script, primary)
                if converted is not None:
                    self._suffix_table, default_script = converted, primary
        self._script = script or default_script
        self._uzbek_latin = lang == "uzb" and self._script == "Latn"
        self._phon = _Phonology(self._script, lang)
        self._noun_keys, self._verb_keys = _section_keys(lang)

        self._neural_available = False
        self._hfst_analyzer = None  # ApertiumMorphProcessor instance
        self._hfst_available = False
        self._lexicon_option = lexicon
        self._lex = None
        self._loaded = False
        self._cache: dict[str, SegmentationResult] = {}
        self._cache_size = cache_size
        # LRU of "is this a lexical base" transducer look-ups
        self._base_cache: OrderedDict[tuple[str, bool], bool] = OrderedDict()
        self._base_cache_size = _BASE_CACHE_SIZE

    def load(self) -> None:
        """Load the available backends (HFST transducer, neural morph model, lexicon)."""
        # 1. Try loading neural morph model
        try:
            from turkicnlp.processors.multilingual_morph_backend import (
                _MorphAnalyzerManager,
            )
            _MorphAnalyzerManager.ensure_downloaded()
            _MorphAnalyzerManager.get_model(self.use_gpu)
            self._neural_available = True
            logger.info("MorphemeTokenizer: neural morph model loaded")
        except Exception as e:
            logger.warning("MorphemeTokenizer: neural morph model unavailable: %s", e)

        # 2. Try loading HFST analyzer
        try:
            from turkicnlp.processors.morphology import ApertiumMorphProcessor
            from turkicnlp.resources.registry import ModelRegistry

            proc = ApertiumMorphProcessor(lang=self.lang)
            base = ModelRegistry.default_dir()

            # Try to find the HFST model path
            from turkicnlp.scripts import get_script_config
            try:
                sc = get_script_config(self.lang)
                apt_script = sc.apertium_script.value if sc.apertium_script else self._script
            except (ValueError, AttributeError):
                apt_script = self._script

            model_dir = base / self.lang / apt_script / "morph" / "apertium"
            if model_dir.exists() and list(model_dir.glob("*.automorf.hfst")):
                proc.load(model_dir)
                self._hfst_analyzer = proc
                self._hfst_available = True
                logger.info("MorphemeTokenizer: HFST analyzer loaded for %s", self.lang)
        except Exception as e:
            logger.debug("MorphemeTokenizer: HFST unavailable for %s: %s", self.lang, e)

        # 3. TurkicLex lexicon (needs no extra packages)
        from turkicnlp.lexicon import find_lexicon

        self._lex = find_lexicon(self.lang, self._lexicon_option, download=True)

        if not self._neural_available and not self._hfst_available and self._lex is None:
            raise RuntimeError(
                f"MorphemeTokenizer: no backend available for '{self.lang}'. "
                "Install turkicnlp[transformers] for neural model, or "
                "turkicnlp[hfst] and run turkicnlp.download() for HFST or the lexicon."
            )

        self._loaded = True

    def segment(self, word: str, labels: bool = False) -> SegmentationResult:
        """Segment a single word into morphemes.

        Strategy (evaluated on a 20-language breadth test set):

        1. Apertium first: every reading of the transducer (up to 8) is turned
           into a segmentation (Apertium lemma = stem, tags = suffix sequence);
           the reading with the fewest unexplained segments wins, ties go to
           the transducer's own disambiguation.
        2. Neural fallback: when the transducer has no analysis, or the best
           Apertium segmentation leaves unexplained material and the neural
           analysis explains more, the neural lemma + UD features are used.
        3. Derivational suffixes inside the stem (causative, passive,
           -lık/-çı/-sız/-lı, ...) are split off when the remaining base is a
           word the transducer knows.

        Results are cached per word form.  Empty or whitespace-only input gives
        a result with no morphemes.

        Args:
            word: A single inflected word form.
            labels: Ignored (labels are always in the result).
        """
        if not self._loaded:
            raise RuntimeError("Call .load() before .segment()")
        if not word or not word.strip():
            return SegmentationResult(word=word, morphemes=[], source="skip")
        if not self._uzbek_latin:
            return self._segment_model_spelling(word)
        # Uzbek Latin: the analysers and suffix tables use 1995 spelling; the
        # result is given in the 2026 alphabet (oʻ gʻ sh ch -> ö ğ ş ç).
        from turkicnlp.scripts import uzbek

        res = self._segment_model_spelling(uzbek.to_model(word))
        return SegmentationResult(
            word=uzbek.from_model(res.word),
            morphemes=[Morpheme(uzbek.from_model(m.surface), m.label) for m in res.morphemes],
            source=res.source,
        )

    def _segment_model_spelling(self, word: str) -> SegmentationResult:
        """:meth:`segment` for a word in the spelling of the analysers.

        For Uzbek Latin that is the 1995 alphabet (used by the SentencePiece
        tokenizer, whose vocabulary was trained on 1995-spelling text).
        """
        if not word or not word.strip():
            return SegmentationResult(word=word, morphemes=[], source="skip")
        cached = self._cache.get(word)
        if cached is None:
            cached = self._segment_uncached(word)
            if len(self._cache) < self._cache_size:
                self._cache[word] = cached
        return SegmentationResult(
            word=cached.word,
            morphemes=[Morpheme(m.surface, m.label) for m in cached.morphemes],
            source=cached.source,
        )

    def clear_cache(self) -> None:
        """Forget cached segmentations."""
        self._cache.clear()
        self._base_cache.clear()

    def _segment_uncached(self, word: str) -> SegmentationResult:
        word = word.strip()
        # Handle Tuvan/Sakha analytic verb forms (space-separated person pronouns)
        if " " in word.strip():
            parts = word.split()
            first_result = self._segment_uncached(parts[0])
            for part in parts[1:]:
                label = _TUVAN_PERSON.get(part, "?")
                first_result.morphemes.append(Morpheme(surface=part, label=label))
            first_result.word = word
            return first_result

        # Punctuation / single character → return as-is
        if len(word) <= 1 or not any(c.isalpha() for c in word):
            return SegmentationResult(
                word=word,
                morphemes=[Morpheme(surface=word, label="STEM")],
                source="skip",
            )

        # --- Neural analysis (used to rank readings and as fallback) ---
        neural = self._try_neural(word)
        neural_upos = neural["upos"] if neural else ""

        # --- 1. Apertium readings: fewest unexplained segments, then agreement
        #        with the neural part of speech, then the transducer's ranking ---
        neural_stem = -1
        if neural and neural.get("lemma"):
            neural_stem = _find_stem_boundary(word, neural["lemma"], self.lang, neural_upos)
        hfst_best = None  # (morphemes, upos, feats)
        best_score = None
        for rank, (morphs, upos, guessed) in enumerate(self._hfst_candidates(word)):
            mismatch = int(bool(neural_upos) and not _upos_compatible(upos, neural_upos))
            # agreement of the stem with the neural lemma separates lexicalised
            # whole-word readings (балалар 'children') from productive ones, and
            # spurious analyses (ada-m-yň) from the intended stem (adam-yň)
            stem_disagree = int(
                neural_stem > 0 and len(morphs[0].surface) != neural_stem
                and (_STEM_AGREEMENT == "all" or (len(morphs) == 1 and neural_stem < len(word)))
            )
            # guesser readings ("<guess>") rank below lexicon readings
            score = (_n_unknown(morphs), int(guessed), stem_disagree, mismatch, rank)
            if best_score is None or score < best_score:
                hfst_best, best_score = (morphs, upos, "_"), score

        neural_best = None
        if neural and (hfst_best is None or _n_unknown(hfst_best[0]) > 0):
            neural_best = self._segment_neural(word, neural)

        # Listed forms of the lexicon, for words the analysers don't explain
        lex_best = None
        unexplained = min((_n_unknown(b[0]) for b in (hfst_best, neural_best) if b), default=99)
        if unexplained > 0:
            lex_best = self._segment_lexicon(word)
            if lex_best and _n_unknown(lex_best[0]) >= unexplained:
                lex_best = None

        if lex_best:
            morphemes, upos, feats = lex_best
            source = "lexicon"
        elif hfst_best and (neural_best is None
                          or _n_unknown(hfst_best[0]) <= _n_unknown(neural_best[0])):
            morphemes, upos, _ = hfst_best
            feats = neural["feats"] if neural else "_"
            source = "hfst" if neural is None else "hybrid"
        elif neural_best:
            morphemes, upos, feats = neural_best
            source = "neural"
        else:
            return SegmentationResult(word=word, morphemes=[Morpheme(surface=word, label="STEM")],
                                      source="none")

        # --- 3. Derivation inside the stem (the neural POS, when it agrees in
        #        class with the reading, decides noun vs. adjective) ---
        deriv_upos = upos
        if upos == "NOUN" and neural_upos == "ADJ":
            deriv_upos = "ADJ"
        morphemes = self._split_derivation(morphemes, deriv_upos)
        morphemes = _normalize_labels(morphemes, upos, feats)
        return SegmentationResult(word=word, morphemes=morphemes, source=source)

    def _allowed_keys(self, upos: str) -> set[str]:
        return self._verb_keys if upos in ("VERB", "AUX") else self._noun_keys

    def _hfst_candidates(self, word: str):
        """Yield (morphemes, upos, guessed) for up to 12 transducer readings, best-ranked first."""
        if not self._hfst_available or self._hfst_analyzer is None:
            return
        try:
            readings = self._hfst_analyzer._analyze(word)
        except Exception as e:  # noqa: BLE001
            logger.debug("HFST analysis failed for '%s': %s", word, e)
            return
        if not readings:
            return
        try:
            best = self._hfst_analyzer._disambiguate(readings)
            readings = [best] + [r for r in readings if r is not best]
        except Exception:  # noqa: BLE001
            pass
        seen = set()
        for r in readings[:12]:
            lemma = r.get("lemma", "")
            pos = r.get("pos", "")
            tags = _normalize_apertium_tags(r.get("feats", []))
            sig = (lemma, pos, tuple(tags))
            if not lemma or sig in seen:
                continue
            seen.add(sig)
            upos = _hfst_pos_to_upos(pos)
            stem_end = _find_stem_boundary(word, lemma, self.lang, upos, lemma_is_stem=True)
            morphs = _segment_by_tags(
                word, stem_end, tags, self._suffix_table, self._phon,
                self._script, self._allowed_keys(upos),
            )
            yield morphs, upos, "guess" in r.get("feats", [])

    def _segment_neural(self, word: str, neural: dict):
        """Segmentation from the neural lemma + UD features (with a VERB retry)."""
        lemma, upos, feats = neural["lemma"], neural["upos"], neural["feats"]

        def run(pos: str) -> list[Morpheme]:
            best = None
            for extend in (True, False):
                stem_end = _find_stem_boundary(word, lemma, self.lang, pos,
                                               extend_linking_vowel=extend)
                morphs = _segment_by_ud_features(
                    word, stem_end, pos, feats, self._suffix_table, self._phon,
                    self._script, self._allowed_keys(pos),
                )
                if best is None or _n_unknown(morphs) < _n_unknown(best):
                    best = morphs
            return best

        morphemes = run(upos)
        if upos in ("NOUN", "ADJ") and len(morphemes) > 1:
            ll = _turkic_lower(lemma, self.lang)
            is_verb_lemma = any(ll.endswith(x) for x in
                                ("mak", "mek", "maq", "mək", "moq", "maa", "mää"))
            if _n_unknown(morphemes) > 0 or is_verb_lemma:
                morphemes_v = run("VERB")
                if (_n_unknown(morphemes_v) < _n_unknown(morphemes)
                        or (_n_unknown(morphemes_v) == _n_unknown(morphemes) and is_verb_lemma)):
                    return morphemes_v, "VERB", feats
        return morphemes, upos, feats

    def _segment_lexicon(self, word: str):
        """Segmentation from the lemma and features that TurkicLex lists for the word."""
        if self._lex is None:
            return None
        from turkicnlp.processors.lexicon import lemma_text

        best = None
        for a in self._lex.analyze(word)[:4]:
            if a.upos in ("X", "SYM"):
                continue
            lemma = lemma_text(a, self._lex, model_spelling=self._uzbek_latin)
            morphs = min(
                (
                    _segment_by_ud_features(
                        word,
                        _find_stem_boundary(word, lemma, self.lang, a.upos, extend_linking_vowel=extend),
                        a.upos, a.feats, self._suffix_table, self._phon, self._script,
                        self._allowed_keys(a.upos),
                    )
                    for extend in (True, False)
                ),
                key=_n_unknown,
            )
            if best is None or _n_unknown(morphs) < _n_unknown(best[0]):
                best = (morphs, a.upos, a.feats)
        return best

    def _is_lexical_base(self, base: str, verb: bool) -> bool:
        """True if the transducer or the lexicon knows *base* as a verb stem / noun or adjective."""
        key = (base, verb)
        cached = self._base_cache.get(key)
        if cached is not None:
            self._base_cache.move_to_end(key)
            return cached
        ok = False
        if self._hfst_available and self._hfst_analyzer is not None and len(base) >= 2:
            try:
                for r in self._hfst_analyzer._analyze(base):
                    if _turkic_lower(r.get("lemma", ""), self.lang) != _turkic_lower(base, self.lang):
                        continue
                    pos = r.get("pos", "")
                    if (verb and pos == "v") or (not verb and pos in ("n", "adj")):
                        ok = True
                        break
            except Exception:  # noqa: BLE001
                ok = False
        if not ok and self._lex is not None and not self._hfst_available and len(base) >= 3:
            from turkicnlp.lexicon import GUESSES
            from turkicnlp.lexicon.keys import fold_key
            from turkicnlp.processors.lexicon import lemma_text

            wanted = ("VERB",) if verb else ("NOUN", "ADJ")
            ok = any(
                a.upos in wanted and a.kind not in GUESSES
                and fold_key(lemma_text(a, self._lex), self.lang) == fold_key(base, self.lang)
                for a in self._lex.analyze(base)
            )
        self._base_cache[key] = ok
        if len(self._base_cache) > self._base_cache_size:
            self._base_cache.popitem(last=False)
        return ok

    def _split_derivation(self, morphemes: list[Morpheme], upos: str) -> list[Morpheme]:
        """Split derivational suffixes off the stem when the base is a known word."""
        if not morphemes or morphemes[0].label != "STEM" or not (self._hfst_available or self._lex):
            return morphemes
        is_verb = upos in ("VERB", "AUX")
        if upos not in ("VERB", "AUX", "NOUN", "ADJ"):
            return morphemes
        # the derivational suffix must produce the word's part of speech:
        # -lık/-çı form nouns, -sız/-lı form adjectives, voice suffixes form verbs
        keys = _DERIV_VERB_KEYS if is_verb else (
            ("lyk", "shi", "siz", "ly") if upos == "NOUN" else ("siz", "ly"))
        stem = morphemes[0].surface
        derived: list[Morpheme] = []
        for _ in range(2):
            low = _turkic_lower(stem, self.lang)
            found = None
            for key in keys:
                for f in _table_forms(key, self._suffix_table):
                    for v in _form_variants(_turkic_lower(f, self.lang), self._script, strict=True):
                        if (len(v) >= 2 or key == "pass") and low.endswith(v) and len(low) - len(v) >= 2:
                            if found is None or len(v) > len(found[1]):
                                if self._is_lexical_base(stem[:len(stem) - len(v)], is_verb):
                                    found = (key, v)
            if not found:
                break
            key, v = found
            cut = len(stem) - len(v)
            derived.insert(0, Morpheme(surface=stem[cut:], label=_TAG_LABELS.get(key, key.upper())))
            stem = stem[:cut]
        if not derived:
            return morphemes
        return [Morpheme(surface=stem, label="STEM")] + derived + morphemes[1:]

    def segment_text(self, text: str) -> list[SegmentationResult]:
        """Segment all words in a text string.

        Tokenizes with the regex tokenizer, then segments each word.
        """
        if not self._loaded:
            raise RuntimeError("Call .load() before .segment_text()")

        from turkicnlp.processors.tokenizer import RegexTokenizer
        from turkicnlp.models.document import Document as Doc

        doc = Doc(text=text, lang=self.lang)
        tokenizer = RegexTokenizer(lang=self.lang)
        tokenizer.load("")
        doc = tokenizer.process(doc)

        results = []
        for sentence in doc.sentences:
            for word in sentence.words:
                results.append(self.segment(word.text))

        return results

    def process(self, doc: Document) -> Document:
        """Add morpheme segmentation to each word in a Document.

        Stores result as ``word._morphemes`` (list of Morpheme).
        """
        if not self._loaded:
            raise RuntimeError("Call .load() before .process()")

        # A document handed over by the Pipeline is already in the models'
        # spelling, and the Pipeline restores the input spelling afterwards.
        segment = (
            self._segment_model_spelling
            if getattr(doc, "_original_text", None) is not None
            else self.segment
        )
        for sentence in doc.sentences:
            for word in sentence.words:
                result = segment(word.text)
                word._morphemes = result.morphemes  # type: ignore[attr-defined]
                word._morpheme_segments = result.segments  # type: ignore[attr-defined]

        doc._processor_log.append(f"morpheme_tokenizer:{self.lang}")
        return doc

    # --- Private helpers ---

    def _try_neural(self, word: str) -> Optional[dict]:
        """Try neural morph analysis, return {lemma, upos, feats} or None."""
        if not self._neural_available:
            return None

        try:
            from turkicnlp.processors.multilingual_morph_backend import (
                _MorphAnalyzerManager,
            )
            from turkicnlp.processors.multilingual_morph_model import (
                resolve_morph_lang,
                tokenize_words,
                encode_chars,
                apply_edit_script,
                UPOS_TAGS,
                UD_MORPH_FEATS,
                LANG_ID_MAP,
            )
            from turkicnlp.processors.multilingual_morph_backend import (
                FEAT_THRESHOLD,
            )
            import torch

            model, device, edit_vocab = _MorphAnalyzerManager.get_model(self.use_gpu)
            short_code, script = resolve_morph_lang(self.lang)
            lang_id = LANG_ID_MAP[short_code]

            words = [word]
            input_ids, attention_mask, word_starts, word_lengths = tokenize_words(
                model.tokenizer, [words], device,
            )
            lang_ids = torch.tensor([lang_id], dtype=torch.long, device=device)
            char_ids = encode_chars([words], max_word_len=1).to(device)

            with torch.no_grad():
                pos_logits, feat_logits, edit_logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    word_starts=word_starts,
                    word_lengths=word_lengths,
                    lang_ids=lang_ids,
                    script=script,
                    char_ids=char_ids,
                )

            pos_id = pos_logits[0, 0].argmax(-1).item()
            upos = UPOS_TAGS[pos_id]

            feat_probs = torch.sigmoid(feat_logits[0, 0])
            active = (feat_probs > FEAT_THRESHOLD).nonzero(as_tuple=True)[0]
            if len(active) == 0:
                feats = "_"
            else:
                feats = "|".join(sorted(
                    UD_MORPH_FEATS[idx.item()] for idx in active
                ))

            edit_id = edit_logits[0, 0].argmax(-1).item()
            edit_str = edit_vocab.decode(edit_id)
            # lowercase (Turkic-aware) lemma; <unk> falls back to identity
            lemma = apply_edit_script(word, "0" if edit_str == "<unk>" else edit_str, self.lang)

            return {"lemma": lemma, "upos": upos, "feats": feats}
        except Exception as e:
            logger.debug("Neural analysis failed for '%s': %s", word, e)
            return None

    def __repr__(self) -> str:
        backends = []
        if self._neural_available:
            backends.append("neural")
        if self._hfst_available:
            backends.append("hfst")
        if self._lex is not None:
            backends.append("lexicon")
        return (
            f"MorphemeTokenizer(lang={self.lang!r}, script={self._script!r}, "
            f"backends=[{', '.join(backends)}])"
        )

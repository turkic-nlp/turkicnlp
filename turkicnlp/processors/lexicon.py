"""
TurkicLex processors and helpers.

:class:`LexiconProcessor` attaches dictionary entries to words. The functions are used by
the lemmatizers and morphological analysers to check their output against the lexicon.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from typing import Optional

from turkicnlp.lexicon import GUESSES, Analysis, Lexicon, find_lexicon
from turkicnlp.lexicon.keys import fold_key
from turkicnlp.models.document import Document
from turkicnlp.processors.base import Processor

_VERBAL = ("VERB", "AUX")
# Dictionaries cite verbs with an ending (gitmek, бару, барыу); the treebanks and analysers of
# the toolkit use the bare stem (git, бар). For each language: citation endings, longest first,
# with what the stem may have in their place. The first replacement is the regular one; the
# others are used if the lexicon lists the resulting stem (оқу -> оқы). Endings without a
# regular one (``None``) are cut only if the lexicon lists the stem.
_MAQ = (("maq", ("",)), ("mək", ("",)), ("mak", ("",)), ("mek", ("",)))
_ARAB = (("ماق", ("",)), ("مەك", ("",)), ("ماك", ("",)), ("مك", ("",)), ("مق", ("",)), ("مک", ("",)))
_AORIST = tuple((e, (None, "", "а", "е", "ы", "и", "у", "ү")) for e in (
    "аар", "ээр", "оор", "өөр", "уур", "үүр", "ыыр", "иир", "ар", "эр", "ер", "ыр", "ир", "ур", "үр", "ор", "өр"))
_STEMS: dict[str, tuple] = {
    "tur": _MAQ, "aze": _MAQ, "tuk": _MAQ, "crh": _MAQ + (("макъ", ("",)), ("мек", ("",))),
    "klj": _MAQ, "ota": _MAQ + _ARAB, "azb": _ARAB, "uig": _ARAB,
    "gag": (("maa", ("",)), ("mää", ("",))),
    "uzb": (("moq", ("",)), ("iş", (None, "", "i")), ("ş", (None, ""))),
    "kaz": (("ю", ("й", "йы", "йі", "")), ("у", ("", "ы", "і"))),
    "kir": (("оо", ("о", "а")), ("өө", ("ө", "е")), ("уу", ("", "у", "ы")), ("үү", ("", "ү", "и"))),
    "tat": (("арга", ("а", "")), ("әргә", ("ә", "")), ("ырга", ("", "ы")), ("ергә", ("", "е")),
            ("рга", ("",)), ("ргә", ("",)), ("ю", ("й", "")), ("у", ("", "ы")), ("ү", ("", "е"))),
    "bak": (("ырға", ("", "ы")), ("ергә", ("", "е")), ("орға", ("", "о")), ("өргә", ("", "ө")),
            ("рға", ("",)), ("ргә", ("",)), ("ыу", ("", "ы")), ("еү", ("", "е")), ("оу", ("", "о")),
            ("өү", ("", "ө")), ("у", ("",)), ("ү", ("",))),
    "kaa": (("ıw", ("", "ı")), ("iw", ("", "i")), ("uw", ("", "u")), ("úw", ("", "ú")), ("w", ("",))),
    "nog": (("ув", ("", "ы")), ("уьв", ("", "и")), ("в", ("",))),
    "kum": (("макъ", ("",)), ("мек", ("",))),
    "krc": (("аргъа", ("", "а")), ("ерге", ("", "е")), ("ыргъа", ("", "ы")), ("ирге", ("", "и")),
            ("ургъа", ("", "у")), ("юрге", ("", "ю")), ("ргъа", ("",)), ("рге", ("",))),
    "kjh": (("арға", ("", "а")), ("ерге", ("", "е")), ("ирге", ("", "и"))) + _AORIST,
    "chv": (("ма", (None, "")), ("ме", (None, ""))),
    "tyv": _AORIST, "alt": _AORIST, "sah": _AORIST,
}


def lexicon_of(proc: Processor) -> Optional[Lexicon]:
    """The lexicon for a processor, from its ``lexicon`` option (see ``find_lexicon``)."""
    return find_lexicon(
        proc.lang, proc.config.get("lexicon"), download=bool(proc.config.get("lexicon_download"))
    )


def verb_stem(lemma: str, lang: str, lex: Optional[Lexicon] = None) -> str:
    """Bare stem of a dictionary-form verb (``gitmek`` -> ``git``), as in the treebanks.

    With a lexicon, stems that its sources list are preferred (Kazakh ``оқу`` -> ``оқы``).
    """
    lemma = lemma.rstrip("-") or lemma
    for ending, stems in _STEMS.get(lang, ()):
        if not lemma.endswith(ending) or len(lemma) < len(ending) + 1 or " " in lemma:
            continue
        base = lemma[: -len(ending)]
        if not any(unicodedata.category(c) != "Mn" for c in base):
            continue
        options = [base + x for x in stems if x is not None]
        if lex is not None:
            for stem in options:
                if len(stem) > 1 and lex._lists_verb(stem):
                    return stem
        if stems[0] is not None and len(options[0]) > 1:
            return options[0]
        if stems[0] is not None:
            return lemma
    return lemma


def citation_forms(stem: str, lang: str) -> list[str]:
    """Dictionary forms that a verb stem can have (``оқы`` -> ``оқу``, ``git`` -> ``gitmek``)."""
    out = []
    for ending, stems in _STEMS.get(lang, ()):
        for x in stems:
            if x is not None and stem.endswith(x) and len(stem) > len(x):
                out.append(stem[: len(stem) - len(x)] + ending)
    return out


def lemma_text(analysis: Analysis, lex: Lexicon, model_spelling: bool = False, dictionary_form: bool = False) -> str:
    """Lemma of a reading in the form that the toolkit uses.

    Args:
        analysis: A reading from :meth:`Lexicon.analyze`.
        lex: The lexicon that the reading comes from.
        model_spelling: Uzbek only: return the 1995 spelling, for text that the pipeline
            converted for the models (it converts lemmas back at the end).
        dictionary_form: Keep the infinitive ending of verbs.
    """
    lemma = analysis.lemma
    if analysis.upos in _VERBAL and not dictionary_form:
        lemma = verb_stem(lemma, lex.lang, lex)
    if model_spelling and lex.lang == "uzb":
        from turkicnlp.scripts import uzbek

        lemma = uzbek.to_model(lemma)
    return lemma


def best_lemma(lex: Lexicon, word: str, upos: Optional[str] = None, model_spelling: bool = False,
               dictionary_form: bool = False) -> Optional[str]:
    """Lemma of the most likely reading of a word, or ``None`` if the lexicon doesn't know it."""
    readings = lex.analyze(word, upos)
    if not readings:
        return None
    top = readings[0]
    if upos in _VERBAL and top.upos not in _VERBAL:
        # A verbal noun or participle that has its own entry: go on to the verb.
        for a in lex.analyze(top.lemma, upos):
            if a.upos in _VERBAL and a.kind == "form":
                return lemma_text(a, lex, model_spelling, dictionary_form)
        stem = verb_stem(top.lemma, lex.lang, lex)
        if stem != top.lemma and lex._lists_verb(stem) and not dictionary_form:
            top = replace(top, lemma=stem)
    elif top.kind == "spelling" and _scripts(word) == _scripts(top.lemma) and top.upos not in _VERBAL:
        # The text uses another accepted spelling: keep it.
        from turkicnlp.processors.morpheme_tokenizer import _turkic_lower

        return word if top.upos == "PROPN" else _turkic_lower(word, lex.lang)
    if lex.lang == "otk" and top.feats == "_" and not _VOWEL.search(top.lemma) and _VOWEL.search(word):
        return word.lower()         # entries from inscriptions are cited without vowels (kagan: qgn)
    return lemma_text(top, lex, model_spelling, dictionary_form)


_VOWEL = re.compile("[aeiouöüıä]", re.IGNORECASE)


def _scripts(text: str) -> set[str]:
    return {unicodedata.name(c, "?").split()[0] for c in text if c.isalpha()}


def in_model_spelling(doc: Document) -> bool:
    """Whether the pipeline handed over text converted to the spelling of the models."""
    return getattr(doc, "_original_text", None) is not None


def refine_lemma(lex: Optional[Lexicon], word: str, lemma: Optional[str], upos: Optional[str],
                 model_spelling: bool = False) -> Optional[str]:
    """Replace a predicted lemma that is no word with the one the lexicon lists.

    The prediction stays if it is known as a lemma, or if the lexicon has no listed reading of
    the word with this part of speech. Neural lemmatizers build lemmas letter by letter and
    sometimes invent words; dictionaries don't.
    """
    if lex is None or not lemma or upos in (None, "PUNCT", "NUM", "SYM", "X", "PROPN"):
        return lemma
    key = fold_key(lemma, lex.lang)
    readings = [a for a in lex.analyze(word, upos) if a.kind not in GUESSES and (
        a.upos == upos or {a.upos, upos} <= set(_VERBAL))]
    if not readings:
        return lemma
    known = {fold_key(x, lex.lang) for a in readings for x in (a.lemma, lemma_text(a, lex))}
    if key in known or lex.has_lemma(lemma, upos):
        return lemma
    # Some models give verbs in their dictionary form (gitmek), others as stems (git): keep that.
    dictionary_form = upos in _VERBAL and verb_stem(lemma, lex.lang) != lemma
    return lemma_text(readings[0], lex, model_spelling, dictionary_form)


def is_wordlike(text: str) -> bool:
    """Whether a token is a word: it has a letter and no digit."""
    return any(c.isalpha() for c in text) and not any(unicodedata.category(c) == "Nd" for c in text)


class LexiconProcessor(Processor):
    """Attach TurkicLex entries to every word as ``word.entries``.

    The entries that fit the word's part of speech come first when a tagger ran before.
    Options: ``lexicon_limit`` (entries per word, default 5) and ``lexicon`` (licence layers).
    """

    NAME = "lexicon"
    PROVIDES = ["lexicon"]
    REQUIRES = ["tokenize"]

    def load(self, model_path: str = "") -> None:
        layers = self.config.get("lexicon")
        if isinstance(layers, Lexicon):
            self._lex = layers
        else:
            self._lex = find_lexicon(self.lang, layers or None, download=False) or Lexicon(
                self.lang, layers=None if isinstance(layers, bool) else layers
            )
        self._limit = int(self.config.get("limit", 5))
        self._loaded = True

    def process(self, doc: Document) -> Document:
        self.check_requirements(doc)
        for word in doc.words:
            word.entries = (
                self._lex.lookup(word.text, word.upos, limit=self._limit) if is_wordlike(word.text) else []
            )
        doc._processor_log.append(f"lexicon:turkiclex-{self.lang}")
        return doc

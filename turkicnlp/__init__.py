"""
TurkicNLP: NLP toolkit for 20+ Turkic languages.

A pip-installable Python NLP library inspired by Stanza's modular architecture,
with adaptations for the low-resource, morphologically rich Turkic language family.

Usage:
    import turkicnlp

    turkicnlp.download("kaz")
    nlp = turkicnlp.Pipeline("kaz", processors=["tokenize", "pos", "lemma", "depparse"])
    doc = nlp("Мен мектепке бардым")

    for sentence in doc.sentences:
        for word in sentence.words:
            print(word.text, word.lemma, word.upos, word.feats)

License:
    Apache-2.0 (library code)
    Apertium FST data (GPL-3.0) and the TurkicLex lexicon (CC BY-SA 4.0) are
    downloaded separately at runtime.
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("turkicnlp")
except PackageNotFoundError:
    __version__ = "unknown"

from turkicnlp.pipeline import Pipeline
from turkicnlp.language_id import LanguageDetection
from turkicnlp.asr import SpeechRecognizer, list_asr_languages
from turkicnlp import llm
from turkicnlp.lexicon import Lexicon
from turkicnlp.llm import LLMClient
from turkicnlp.resources.downloader import download, list_languages, list_processors

__all__ = [
    "Pipeline",
    "LanguageDetection",
    "Lexicon",
    "SpeechRecognizer",
    "list_asr_languages",
    "download",
    "list_languages",
    "list_processors",
    "llm",
    "LLMClient",
]

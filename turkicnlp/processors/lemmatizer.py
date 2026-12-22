"""
Lemmatization processors.

Provides :class:`DictionaryLemmatizer` (look-up in the TurkicLex lexicon) and
:class:`NeuralLemmatizer` (seq2seq character-level model, placeholder).
"""

from __future__ import annotations

from typing import Optional

from turkicnlp.lexicon import Lexicon
from turkicnlp.lexicon.keys import fold_key
from turkicnlp.models.document import Document
from turkicnlp.processors.base import Processor
from turkicnlp.processors.lexicon import best_lemma, in_model_spelling, is_wordlike


class DictionaryLemmatizer(Processor):
    """Lemmatizer that looks words up in the TurkicLex lexicon.

    Works for all languages of the toolkit, needs no neural model and no part-of-speech tags
    (it uses them if they are there). Steps for each word:

    1. entries and listed inflected forms of the lexicon, ranked by part of speech, frequency
       and number of sources;
    2. corpus words that suffix rules led to an entry;
    3. the lemma of a processor that ran before (e.g. ``morph``), if there is one;
    4. the lower-cased word itself.

    Options (pass them to the pipeline with the prefix ``lemma_``):
        ``verb_form``: ``"stem"`` (default, ``git``, as the other lemmatizers of the toolkit)
        or ``"dictionary"`` (``gitmek``).
    """

    NAME = "lemma"
    PROVIDES = ["lemma"]
    REQUIRES = ["tokenize"]

    def load(self, model_path: str = "") -> None:
        """Open the lexicon; the open layer is downloaded if nothing is installed.

        Args:
            model_path: Folder with lexicon files. Empty for the model folder.
        """
        setting = self.config.get("lexicon")
        if isinstance(setting, Lexicon):
            self._lex = setting
        else:
            layers = None if isinstance(setting, bool) else setting
            self._lex = Lexicon(self.lang, layers=layers, path=model_path or None)
        self._dictionary_form = self.config.get("verb_form", "stem") == "dictionary"
        self._loaded = True

    def lemmatize(self, text: str, upos: Optional[str] = None, model_spelling: bool = False) -> Optional[str]:
        """Lemma of one word, or ``None`` if the lexicon doesn't know it."""
        lemma = best_lemma(self._lex, text, upos, model_spelling, self._dictionary_form)
        if lemma is None and "'" in (key := fold_key(text, self.lang)):
            # Proper name + suffix: Ankara'da
            stem = text[: key.index("'")]
            if text[:1].isupper() and stem:
                return stem
        return lemma

    def process(self, doc: Document) -> Document:
        """Assign a lemma to each word."""
        self.check_requirements(doc)
        model_spelling = in_model_spelling(doc)
        for word in doc.words:
            if word.upos in ("PUNCT", "SYM", "NUM") or not is_wordlike(word.text):
                word.lemma = word.text
                continue
            lemma = self.lemmatize(word.text, word.upos, model_spelling)
            if lemma is None:
                earlier = [p["lemma"] for p in word._provenance.values() if p.get("lemma")]
                if earlier:
                    lemma = earlier[-1]
                elif word.upos == "PROPN":
                    lemma = word.text
                else:
                    from turkicnlp.processors.morpheme_tokenizer import _turkic_lower

                    lemma = _turkic_lower(word.text, self.lang)
            word.lemma = lemma
        doc._processor_log.append("lemma:dictionary")
        return doc


class NeuralLemmatizer(Processor):
    """Neural lemmatizer using a character-level seq2seq model.

    Generates lemmas character-by-character, conditioned on the surface
    form and UPOS tag.
    """

    IMPLEMENTED = False  # placeholder, see ROADMAP.md
    NAME = "lemma"
    PROVIDES = ["lemma"]
    REQUIRES = ["tokenize", "pos"]

    def load(self, model_path: str) -> None:
        """Load neural lemmatizer model."""
        raise NotImplementedError(
            "NeuralLemmatizer.load not yet implemented."
        )

    def process(self, doc: Document) -> Document:
        """Generate lemmas for each word using the neural model."""
        raise NotImplementedError(
            "NeuralLemmatizer.process not yet implemented."
        )

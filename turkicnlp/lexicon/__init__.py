"""Word look-up in TurkicLex, the lexical knowledge graph of the Turkic languages.

    >>> import turkicnlp
    >>> turkicnlp.download("kaz", processors=["lexicon"])
    >>> lex = turkicnlp.Lexicon("kaz")
    >>> entry = lex.lookup("кітаптар")[0]
    >>> entry.lemma, entry.upos
    ('кітап', 'NOUN')
    >>> [t.word for t in entry.translations("tur")]
    ['kitap', ...]

See ``docs/lexicon.md``.
"""

from turkicnlp.lexicon.core import (
    GUESSES,
    LAYER_LICENSES,
    Analysis,
    Cognate,
    Entry,
    Form,
    Lexicon,
    LexiconNotInstalled,
    Sense,
    Translation,
    find_lexicon,
    lexicon_installed,
)
from turkicnlp.lexicon.keys import fold_key

__all__ = [
    "GUESSES",
    "LAYER_LICENSES",
    "Analysis",
    "Cognate",
    "Entry",
    "Form",
    "Lexicon",
    "LexiconNotInstalled",
    "Sense",
    "Translation",
    "find_lexicon",
    "fold_key",
    "lexicon_installed",
]

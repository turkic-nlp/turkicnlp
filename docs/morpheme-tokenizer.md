# Morpheme tokenizer

[← Documentation](README.md)

The `MorphemeTokenizer` segments inflected Turkic words into labelled surface morphemes. For every word it converts
each Apertium HFST reading into a segmentation by matching the reading's tags against language-specific suffix
allomorph tables (vowel harmony, consonant alternations, buffer consonants), and keeps the reading that explains the
whole word, breaking ties by agreement with the neural (Glot500) lemma and part of speech. Derivational suffixes are
split only when the transducer confirms the shorter stem. When the transducer has no usable reading, the neural
analysis is segmented instead. For words that neither explains, the lemma and features that the
[TurkicLex lexicon](lexicon.md) lists are used (`result.source == "lexicon"`). It also
works with only one of these sources, with lower accuracy. `MorphemeTokenizer(lang, lexicon=False)` leaves the lexicon out.

`load()` downloads what is missing: the Apertium transducer, the lexicon and the Glot500 model (one for all
languages). `print(tok)` shows which of them are in use.

On a 483-word test set covering 13 word categories in 20 languages, the hybrid segments 89% of the words exactly
(Apertium only: 79%, neural only: 68%; measured with version 0.5.0, without the lexicon). The test set and the evaluation script are in the paper's companion
repository; segmentation is weakest for derivation and in languages with small Apertium lexicons
(see [ROADMAP.md](../ROADMAP.md#2-known-issues)).

```python
from turkicnlp.processors.morpheme_tokenizer import MorphemeTokenizer

# --- Kazakh ---
tok = MorphemeTokenizer(lang="kaz")
tok.load()

result = tok.segment("бармадым")
print(result.segments)
# ['бар', 'ма', 'ды', 'м']

print(result.labeled)
# [('бар', 'STEM'), ('ма', 'NEG'), ('ды', 'PST'), ('м', '1SG')]

result = tok.segment("оқығандар")
print(result.labeled)
# [('оқы', 'STEM'), ('ған', 'PTCP.PST'), ('дар', 'PLUR')]

# --- Turkish ---
tok = MorphemeTokenizer(lang="tur")
tok.load()

result = tok.segment("evlerinden")
print(result.labeled)
# [('ev', 'STEM'), ('ler', 'PLUR'), ('in', 'POSS.2SG'), ('den', 'ABL')]

result = tok.segment("gidiyorlar")
print(result.labeled)
# [('gid', 'STEM'), ('iyor', 'PROG'), ('lar', '3PL')]

# Apostrophe boundaries are handled for proper nouns
result = tok.segment("İstanbul'da")
print(result.labeled)
# [('İstanbul', 'STEM'), ("'da", 'LOC')]

# --- Uzbek ---
tok = MorphemeTokenizer(lang="uzb")
tok.load()

result = tok.segment("kitobimdan")
print(result.labeled)
# [('kitob', 'STEM'), ('im', 'POSS.1SG'), ('dan', 'ABL')]

result = tok.segment("bolalarning")
print(result.labeled)
# [('bola', 'STEM'), ('lar', 'PLUR'), ('ning', 'GEN')]
```

It works for 22 languages: 20 with an Apertium transducer, Ottoman Turkish and Khalaj with the neural model and the
lexicon only. There is a suffix table for Iranian Azerbaijani, too (`turkicnlp/resources/morpheme_rules.json`), but no
analyser, and its lexicon is too small: words stay whole. Old Turkic has neither. Results are cached per word (`MorphemeTokenizer(lang, cache_size=...)`).

`tok.segment_text("…")` splits a text into words first and returns one result per word. The tokenizer is not a pipeline
processor; `tok.process(doc)` adds the morphemes to the words of a document (`word._morphemes`).

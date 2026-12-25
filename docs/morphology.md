# Morphology and lemmatization

[← Documentation](README.md)

Four backends give lemmas, parts of speech and features. All of them can use the [TurkicLex lexicon](lexicon.md).

| Backend | Gives | Languages |
|---|---|---|
| `morph=apertium` | lemma, UPOS, features | 20 |
| `lemma=stanza` | lemma | 9 |
| `morph_neural`, `lemma=multilingual_glot500_morph` | lemma, UPOS, features | 22 |
| `lemma=dictionary` | lemma | 24 |

## Dictionary lemmatizer

`lemma_backend="dictionary"` looks every word up in the lexicon. It needs no neural model and no tagger, opens in
milliseconds and is the default lemmatizer of Iranian Azerbaijani and Old Turkic, which have no other.

```python
import turkicnlp

nlp = turkicnlp.Pipeline("tyv", processors=["lemma"], lemma_backend="dictionary")
print([(w.text, w.lemma) for w in nlp("Кижилер номнарны номчуп турган.").words])
# [('Кижилер', 'кижи'), ('номнарны', 'ном'), ('номчуп', 'номчу'), ('турган', 'тур'), ('.', '.')]
```

For each word it tries, in this order:

1. entries and listed inflected forms, ranked by part of speech (if a tagger ran), frequency and number of sources;
2. corpus words that TurkicLex led to an entry, and the suffix rules of the language, if the rest is a known stem;
3. the lemma of a processor that ran before, e.g. `morph`;
4. the word in lower case.

Verbs get their bare stem (`git`), like in the treebanks; `lemma_verb_form="dictionary"` gives `gitmek`.

## Apertium with the lexicon

```python
nlp = turkicnlp.Pipeline("kaz", processors=["tokenize", "morph"])
for w in nlp("Мейірбике балаларға ерте кітап оқыды.").words:
    print(w.text, w.lemma, w.upos, w.feats)
```

The lexicon helps the transducer in two places: words that it doesn't know get the lemma, part of speech and
features of their entry, and among several readings the one that dictionaries list gets a small bonus. The curated
closed-class lists of the toolkit keep priority.

On the TueCL treebanks (600 to 1,000 words per language) the lexicon (open layer, release 2026-12-23) changes the Apertium
results as follows:

| | UPOS without | UPOS with | Lemma without | Lemma with |
|---|---:|---:|---:|---:|
| Turkish | 70.9 | 74.0 | 82.9 | 85.9 |
| Azerbaijani | 32.5 | 60.8 | 51.5 | 67.8 |
| Turkmen | 56.0 | 68.1 | 74.1 | 82.6 |
| Kazakh | 82.4 | 82.5 | 87.6 | 88.0 |
| Kyrgyz | 73.4 | 75.3 | 86.7 | 87.4 |
| Uzbek | 77.0 | 79.3 | 85.1 | 87.1 |
| Bashkir | 60.0 | 65.1 | 78.9 | 82.6 |
| Uyghur | 64.5 | 68.4 | 84.8 | 86.4 |

Accuracy in percent on the words of the treebank, without punctuation; case and spelling variants of a lemma count as equal. Read the gains as an upper bound: TurkicLex contains the lemmas of these
treebanks, and the ranking of readings was set on them.

Stanza and the Glot500 model build lemmas letter by letter and can produce non-words. If the predicted lemma is no
known word and the lexicon lists the form with the same part of speech, the listed lemma replaces it.

`Pipeline(..., lexicon=False)` turns all of this off, `lemma_lexicon=False` or `morph_lexicon=False` for one
processor.

## Neural Morphological Analyzer & Lemmatizer (Glot500)

The multilingual Glot500-based morph model provides UPOS tagging, UD morphological features, and lemmatization for 22 Turkic languages.

```python
import turkicnlp

# Download tokenizer + multilingual Glot500 morph model
turkicnlp.download("tur", processors=["tokenize", "morph_neural"])

nlp = turkicnlp.Pipeline(
    "tur",
    processors=["tokenize", "morph_neural"],
)

doc = nlp("Çocuklar okula gidiyorlar.")

for sentence in doc.sentences:
    for word in sentence.words:
        print(f"{word.text:20} {word.upos:6} {word.lemma:15} {word.feats}")
```

Output:
```
Çocuklar             NOUN   çocuk           Case=Nom|Number=Plur
okula                NOUN   okul            Case=Dat|Number=Sing
gidiyorlar           VERB   gitmek          Aspect=Prog|Mood=Ind|Number=Plur|Person=3|Tense=Pres|VerbForm=Fin
.                    PUNCT  .               _
```

The morph analyzer also works for low-resource languages:

```python
# Sakha (Yakut) — directly trained
turkicnlp.download("sah", processors=["tokenize", "morph_neural"])
nlp = turkicnlp.Pipeline("sah", processors=["tokenize", "morph_neural"])
doc = nlp("Мин оскуолаҕа бардым.")

# Karakalpak — zero-shot via Uzbek proxy embedding
turkicnlp.download("kaa", processors=["tokenize", "morph_neural"])
nlp = turkicnlp.Pipeline("kaa", processors=["tokenize", "morph_neural"])
doc = nlp("Men mektepke bardım.")
```

## Generate forms

The Apertium transducers also work the other way round. This is not part of the pipeline yet:

```python
import turkicnlp
from turkicnlp.processors.morphology import ApertiumMorphProcessor
from turkicnlp.resources.registry import ModelRegistry

turkicnlp.download("kaz", processors=["morph"])
morph = ApertiumMorphProcessor("kaz")
morph.load(ModelRegistry.get_model_path("kaz", "morph", "apertium", script="Cyrl"))
morph.generate("кітап", ["n", "pl", "px1sg", "dat"])      # 'кітаптарыма'
```

The tags are those of [Apertium](https://wiki.apertium.org/wiki/List_of_symbols).

## Apertium FST Quality Levels

| Level | Description | Languages |
|---|---|---|
| **Production** | >90% coverage on news text | Turkish, Kazakh, Tatar |
| **Stable** | Good coverage, actively maintained | Kyrgyz, Uzbek |
| **Beta** | Reasonable coverage, some gaps | Azerbaijani (many common verbs missing), Turkmen, Bashkir, Uyghur, Crimean Tatar, Chuvash |
| **Prototype** | Limited coverage, experimental | Gagauz, Sakha, Karakalpak, Nogai, Kumyk, Karachay-Balkar, Altai, Tuvan, Khakas |

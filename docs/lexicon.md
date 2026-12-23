# Lexicon (TurkicLex)

[← Documentation](README.md)

`Lexicon` looks up words of all 24 languages in [TurkicLex](https://github.com/turkic-nlp/turkic-lex), a lexical
knowledge graph merged from dictionaries, wordnets, Wiktionary, Apertium and corpora. For a word or one of its
inflected forms it gives the entry, part of speech, grammatical features, translations, senses, all listed forms,
related words in other languages, and the corpus frequency.

```python
from turkicnlp import Lexicon

lex = Lexicon("kaz")                 # downloads the open layer on first use, then opens in milliseconds
entry = lex.lookup("кітаптарды")[0]

entry.lemma, entry.upos              # ('кітап', 'NOUN')
entry.analysis.feats                 # 'Case=Acc|Number=Plur'
[t.word for t in entry.translations("eng")]            # ['book', 'books']
[t.word for t in entry.translations("tur", limit=2)]   # ['kitap', 'betik']
entry.senses[0].definition           # 'a written work or composition that has been published ...'
entry.senses[0].wikidata             # 'Q571'
entry.forms                          # listed forms with their features
entry.cognates                       # words of the same origin in other languages
entry.spellings, entry.cts           # (('кітап', 'kitap'), 'kitap'): all scripts, Common Turkic Alphabet
entry.frequency, entry.n_sources     # (588936, 20)
```

`entry.to_dict()` returns everything as plain Python data, e.g. for JSON.

## Look-ups

```python
lex.lookup("алма")                    # every entry, the most likely one first
lex.lookup("алма", upos="VERB")       # with a known part of speech
lex.lemmatize("балаларымызға")        # 'бала'
lex.translate("су", "tur", limit=1)   # [Translation(lang='tur', word='su', status='attested', ...)]
lex.is_word("кітап")                  # True; also: "кітап" in lex
lex.frequency("кітап")                # occurrences of the entry in the TurkicLex corpora
lex.search("кітап", limit=5)          # entries that begin with it: кітап, кітапхана, кітапханашы, ...
lex.analyze("балаларымызға")[0].feats # 'Case=Dat|Number=Plur|Number[psor]=Plur|Person[psor]=1'
```

Upper and lower case don't matter, and a word can be written in any script of the language: `шаҳар`, `shahar` and
`şahar` find the same Uzbek entry, `kitap` finds Kazakh `кітап`.

`analyze()` returns the readings behind a look-up. Their `kind` says how sure they are:

| `kind` | Meaning |
|---|---|
| `lemma`, `spelling` | the word is an entry, or another spelling of one |
| `form` | an inflected form that a source lists |
| `corpus` | a corpus word that TurkicLex led to the entry with suffix rules |
| `rule` | no source has the word; its suffixes were taken off and the rest is an entry |

`is_word()` accepts only the first two rows. Translations have a `status`: `attested` if a source states them,
`inferred` if TurkicLex derived them from other links; `translations(inferred=False)` leaves the second kind out.
`confidence` is the share of links with the same kind of evidence that an independent resource confirms.

## In a pipeline

The processor `lexicon` attaches the entries to every word. After a tagger, entries with the right part of speech
come first.

```python
import turkicnlp

nlp = turkicnlp.Pipeline("kaz", processors=["lexicon"])
for word in nlp("Балалар кітап оқыды.").words:
    if word.entries:
        best = word.entries[0]
        print(word.text, best.lemma, best.upos, [t.word for t in best.translations("eng", limit=3)])
# Балалар бала NOUN ['child', 'boy', 'baby']
# кітап кітап NOUN ['book', 'books']
# оқыды оқу VERB ['read', 'to read', 'to study']
```

The [lemmatizers, morphological analysers](morphology.md) and the [morpheme tokenizer](morpheme-tokenizer.md) use
the same files without being asked. `Pipeline(..., lexicon=False)` or the environment variable
`TURKICNLP_LEXICON=off` switches that off.

## Layers and licences

The data comes in three layers. Only the open one is downloaded unless you ask for more; all installed layers are used.

| Layer | Licence | Contents |
|---|---|---|
| `open` | CC BY-SA 4.0 | default |
| `gpl` | GPL-3.0 | add-on: entries built from GPL sources (Apertium, KeNet) |
| `nc` | CC BY-NC-SA 4.0 | add-on: entries from non-commercial dictionaries |

```python
turkicnlp.download("kaz", processors=["lexicon"], lexicon_layers=["open", "gpl", "nc"])

Lexicon("kaz")                       # every installed layer
Lexicon("kaz", layers="open")        # only the open one
entry.license                        # licence of one entry
nlp = turkicnlp.Pipeline("kaz", processors=["lexicon"], lexicon=["open"])
```

## Updates

A new version of TurkicNLP can point to a newer lexicon. Files that are already installed stay in use until you download
them again:

```python
turkicnlp.download("kaz", processors=["lexicon"])      # name the layers, too, if you use more than the open one
```

## Size and speed

Files are SQLite databases in `~/.turkicnlp/models/<lang>/lexicon/`. They are opened, not loaded into memory, so
opening takes the same few milliseconds for every language.

Measured with Turkish, the largest file (290 MB): opening takes about 1 ms, the first look-up of a word about 0.1 ms and
a repeated one about 0.04 ms (one CPU core, 10,000 words).

| Language | Code | Open entries | Listed forms | Download | With all layers: entries | Download |
|---|---|---:|---:|---:|---:|---:|
| Turkish | `tur` | 254,442 | 3,813,931 | 80 MB | 478,567 | 130 MB |
| Kazakh | `kaz` | 39,875 | 159,638 | 13 MB | 91,372 | 23 MB |
| Tatar | `tat` | 58,548 | 348,393 | 15 MB | 111,113 | 23 MB |
| Azerbaijani | `aze` | 34,953 | 995,496 | 22 MB | 57,427 | 28 MB |
| Iranian Azerbaijani | `azb` | 211 | 0 | 0.1 MB | 1,121 | 0.5 MB |
| Kyrgyz | `kir` | 38,147 | 193,478 | 10 MB | 56,909 | 14 MB |
| Uzbek | `uzb` | 92,670 | 590,523 | 22 MB | 108,992 | 31 MB |
| Turkmen | `tuk` | 15,599 | 51,757 | 5 MB | 37,111 | 12 MB |
| Bashkir | `bak` | 13,929 | 90,299 | 6 MB | 107,961 | 14 MB |
| Uyghur | `uig` | 58,476 | 248,488 | 12 MB | 413,764 | 62 MB |
| Crimean Tatar | `crh` | 9,553 | 51,124 | 3 MB | 33,047 | 6 MB |
| Chuvash | `chv` | 9,362 | 29,249 | 3 MB | 65,959 | 10 MB |
| Gagauz | `gag` | 4,011 | 11,242 | 1 MB | 8,819 | 2 MB |
| Sakha (Yakut) | `sah` | 14,760 | 588,064 | 12 MB | 43,194 | 15 MB |
| Karakalpak | `kaa` | 10,103 | 21,847 | 2 MB | 104,506 | 13 MB |
| Nogai | `nog` | 3,046 | 5,185 | 0.7 MB | 4,202 | 1 MB |
| Kumyk | `kum` | 6,625 | 52,965 | 2 MB | 11,353 | 4 MB |
| Karachay-Balkar | `krc` | 4,026 | 11,555 | 1 MB | 10,567 | 2 MB |
| Altai | `alt` | 4,301 | 50,552 | 2 MB | 5,170 | 2 MB |
| Tuvan | `tyv` | 5,200 | 24,188 | 2 MB | 26,973 | 5 MB |
| Khakas | `kjh` | 1,800 | 4,323 | 0.6 MB | 18,972 | 2 MB |
| Ottoman Turkish | `ota` | 16,916 | 47,012 | 3 MB | 39,797 | 7 MB |
| Old Turkic | `otk` | 32,269 | 6,643 | 3 MB | 36,875 | 5 MB |
| Khalaj | `klj` | 1,137 | 32,616 | 0.6 MB | 1,241 | 0.7 MB |

Coverage differs a lot. Iranian Azerbaijani and Khalaj have very few entries, and for Bashkir, Chuvash, Sakha,
Karakalpak and Khakas most entries are in the two add-ons.

## Cite

The lexicon is TurkicLex release 2026-12-23. Its sources and their licences are listed in the
[TurkicLex repository](https://github.com/turkic-nlp/turkic-lex).

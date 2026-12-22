# Lexicon (TurkicLex)

[← Documentation](README.md)

`Lexicon` looks up words of all 24 languages in [TurkicLex](https://github.com/turkic-nlp/turkic-lex), a lexical
knowledge graph merged from dictionaries, wordnets, Wiktionary, Apertium and corpora. For a word or one of its
inflected forms it gives the entry, part of speech, grammatical features, translations, senses, all listed forms,
related words in other languages, and the corpus frequency. It needs no extra package.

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

## Size and speed

Files are SQLite databases in `~/.turkicnlp/models/<lang>/lexicon/`. They are opened, not loaded into memory, so
opening takes the same few milliseconds for every language.

Measured with Turkish, the largest file (290 MB): opening takes about 1 ms, the first look-up of a word about 0.1 ms and
a repeated one about 0.04 ms (one CPU core, 10,000 words).

| Language | Code | Open entries | Listed forms | Download | With all layers: entries | Download |
|---|---|---:|---:|---:|---:|---:|
| Turkish | `tur` | 254,613 | 3,813,993 | 80 MB | 479,249 | 130 MB |
| Kazakh | `kaz` | 43,047 | 160,729 | 14 MB | 96,968 | 24 MB |
| Tatar | `tat` | 58,582 | 348,391 | 15 MB | 111,197 | 23 MB |
| Azerbaijani | `aze` | 34,978 | 995,676 | 22 MB | 57,493 | 28 MB |
| Iranian Azerbaijani | `azb` | 211 | 0 | 0.1 MB | 1,121 | 0.5 MB |
| Kyrgyz | `kir` | 38,158 | 193,622 | 10 MB | 56,946 | 14 MB |
| Uzbek | `uzb` | 92,693 | 590,523 | 22 MB | 109,054 | 31 MB |
| Turkmen | `tuk` | 15,608 | 51,757 | 5 MB | 37,137 | 12 MB |
| Bashkir | `bak` | 13,942 | 90,299 | 6 MB | 108,038 | 14 MB |
| Uyghur | `uig` | 58,485 | 248,488 | 12 MB | 415,043 | 64 MB |
| Crimean Tatar | `crh` | 9,562 | 51,124 | 3 MB | 33,080 | 6 MB |
| Chuvash | `chv` | 9,372 | 29,250 | 3 MB | 66,031 | 10 MB |
| Gagauz | `gag` | 4,015 | 11,247 | 1 MB | 8,829 | 2 MB |
| Sakha (Yakut) | `sah` | 14,770 | 588,091 | 12 MB | 43,260 | 15 MB |
| Karakalpak | `kaa` | 10,323 | 21,847 | 2 MB | 105,165 | 13 MB |
| Nogai | `nog` | 3,049 | 5,185 | 0.7 MB | 4,209 | 1 MB |
| Kumyk | `kum` | 6,629 | 52,965 | 2 MB | 11,380 | 4 MB |
| Karachay-Balkar | `krc` | 4,028 | 11,555 | 1 MB | 10,591 | 2 MB |
| Altai | `alt` | 4,314 | 50,552 | 2 MB | 5,187 | 2 MB |
| Tuvan | `tyv` | 5,205 | 24,188 | 2 MB | 27,019 | 5 MB |
| Khakas | `kjh` | 1,812 | 4,323 | 0.6 MB | 18,991 | 2 MB |
| Ottoman Turkish | `ota` | 16,926 | 47,023 | 3 MB | 39,807 | 7 MB |
| Old Turkic | `otk` | 32,270 | 6,643 | 3 MB | 36,876 | 5 MB |
| Khalaj | `klj` | 1,139 | 32,622 | 0.6 MB | 1,244 | 0.7 MB |

Coverage differs a lot. Iranian Azerbaijani and Khalaj have very few entries, and for Bashkir, Chuvash, Sakha,
Karakalpak and Khakas most entries are in the two add-ons.

## Cite

The lexicon is TurkicLex release 2026-12-22. Its sources and their licences are listed in the
[TurkicLex repository](https://github.com/turkic-nlp/turkic-lex).

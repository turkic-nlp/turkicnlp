<p align="center">
  <img src="https://sherzod-hakimov.github.io/images/cover.png" alt="TurkicNLP — Six Branches of Turkic Language Family" width="200">
</p>

<h1 align="center">TurkicNLP</h1>

<p align="center">
  <strong>NLP toolkit for 24 Turkic languages</strong> — a pip-installable Python library inspired by <a href="https://stanfordnlp.github.io/stanza/">Stanza</a>, with adaptations for the low-resource, morphologically rich Turkic language family.
</p>

<p align="center">
  Maintained by <a href="https://sherzod-hakimov.github.io/">Sherzod Hakimov</a>
</p>

<p align="center">
  <a href="https://github.com/turkic-nlp/turkicnlp/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11 or later"></a>
  <img src="https://img.shields.io/badge/status-alpha-orange.svg" alt="Status: Alpha">
  <img src="https://img.shields.io/badge/languages-24_Turkic-green.svg" alt="24 Turkic Languages">
  <a href="https://github.com/turkic-nlp/turkicnlp/actions/workflows/test-installation.yml"><img src="https://github.com/turkic-nlp/turkicnlp/actions/workflows/test-installation.yml/badge.svg" alt="Package Installation Tests"></a>
</p>

<p align="center">
  <a href="#installation"><strong>Install</strong></a> ·
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="https://github.com/turkic-nlp/turkicnlp/blob/main/docs/README.md"><strong>Documentation</strong></a> ·
  <a href="https://github.com/turkic-nlp/turkicnlp/blob/main/ROADMAP.md"><strong>Roadmap</strong></a> ·
  <a href="https://github.com/turkic-nlp/turkicnlp/blob/main/CONTRIBUTING.md"><strong>Contributing</strong></a> ·
  <a href="https://github.com/turkic-nlp/turkicnlp/blob/main/CHANGELOG.md">Changelog</a> ·
  <a href="https://arxiv.org/pdf/2602.19174">Paper</a> ·
  <a href="https://github.com/turkic-nlp/turkic-nlp-code-samples">Notebooks</a> ·
  <a href="https://huggingface.co/turkicnlp">🤗 Models &amp; data</a> ·
  <a href="https://discord.gg/CeVTbGpmMQ">Discord</a>
</p>

> **Help us cover every Turkic language.** Native speakers, linguists and developers are all welcome — see
> **[CONTRIBUTING.md](https://github.com/turkic-nlp/turkicnlp/blob/main/CONTRIBUTING.md)** for how to get started, and **[ROADMAP.md](https://github.com/turkic-nlp/turkicnlp/blob/main/ROADMAP.md)** for planned
> features, known issues and open ideas you can pick up.

## What is in it

| Component | What it does | Languages |
|---|---|:---:|
| [Lexicon](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/lexicon.md) | dictionary look-up: lemma, part of speech, translations, senses, forms, related words ([TurkicLex](https://github.com/turkic-nlp/turkic-lex)) | 24 |
| [Tokenizer](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/tokenization.md) | sentences and words, rule-based or with Stanza; multi-word tokens | 24 (Stanza: 9) |
| [Morphology and lemmatizer](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/morphology.md) | lemma, part of speech and features with Apertium, Stanza, Glot500 or the lexicon | 22 (lemmas: 24) |
| [Morpheme tokenizer](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/morpheme-tokenizer.md) | splits words into labelled morphemes: *ev-ler-in-den* | 22 |
| [Subword tokenizer](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/sp-tokenize.md) | SentencePiece over morphemes, for training language models; bring your own model | 22 |
| [Named entities and entity linking](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/ner-linking.md) | finds people, places, organisations and events and links them to Wikidata, across spellings and scripts | 21 |
| [Tagger and parser](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/stanza.md) | Stanza models trained on Universal Dependencies treebanks; also NER for 2 languages | 9 |
| [Multilingual tagger and parser](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/pos-parsing.md) | one Glot500 model for many languages | 15 |
| [Scripts and transliteration](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/scripts-transliteration.md) | script detection, Latin, Cyrillic, Perso-Arabic, Old Turkic runes, Common Turkic Alphabet | 24 |
| [Language identification](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/language-identification.md) | GlotLID | 1,000+ labels |
| [Embeddings and translation](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/embeddings-translation.md) | sentence vectors and machine translation with NLLB-200 | 11 |
| [Speech recognition](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/speech-recognition.md) | speech to text and on to analysis, Omnilingual ASR | 20 |
| [LLM backend](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/llm.md) | morphology, NER, translation, sentiment, spelling with a local model, OpenAI or Claude | 24 |

[Which component works for which language](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/languages.md) · [How the parts fit together](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/architecture.md)

## Installation

```bash
pip install turkicnlp
```

Python 3.11 or later, on Linux, macOS and Windows. This includes all components; models are downloaded on first use.
[Installation notes](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/installation.md)

## Quick start

```python
import turkicnlp

nlp = turkicnlp.Pipeline("kaz", processors=["tokenize", "pos", "lemma", "depparse"])   # downloads models on first use
doc = nlp("Мен мектепке бардым")

for word in doc.words:
    print(word.text, word.lemma, word.upos, word.feats)
print(doc.to_conllu())
```

Look up a word, in any inflected form and any script:

```python
from turkicnlp import Lexicon

lex = Lexicon("kaz")                                  # any of the 24 languages
entry = lex.lookup("кітаптарды")[0]
entry.lemma, entry.upos                               # ('кітап', 'NOUN')
[t.word for t in entry.translations("tur")]           # ['kitap', 'betik']
[t.word for t in entry.translations("eng")]           # ['book', 'books']
```

Find out who and what a text is about, with Wikidata numbers that are the same in every language and script:

```python
nlp = turkicnlp.Pipeline("kaz", processors=["ner", "nel"])
for e in nlp("Тоқаев Анкараға барды.").entities:
    print(e.text, e.type, e.wikidata, e.name)         # Тоқаев PER Q200881 Kassym-Jomart Tokayev ...
```

`Pipeline`, `Document`, `Sentence` and `Word` work like in [Stanza](https://stanfordnlp.github.io/stanza/). More:
[quick start](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/quickstart.md), [all documentation](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/README.md), [notebooks](https://github.com/turkic-nlp/turkic-nlp-code-samples).

## Languages

- **Oghuz**: Turkish, Azerbaijani, Iranian Azerbaijani, Turkmen, Gagauz
- **Kipchak**: Kazakh, Kyrgyz, Tatar, Bashkir, Crimean Tatar, Karakalpak, Nogai, Kumyk, Karachay-Balkar
- **Karluk**: Uzbek, Uyghur
- **Siberian**: Sakha (Yakut), Altai, Tuvan, Khakas
- **Oghur**: Chuvash · **Arghu**: Khalaj · **Historical**: Ottoman Turkish, Old Turkic

## Citation

If you use TurkicNLP in your research, please cite:

```bibtex
@misc{hakimov2026turkicnlpnlptoolkit,
      title={TurkicNLP: An NLP Toolkit for Turkic Languages}, 
      author={Sherzod Hakimov},
      year={2026},
      eprint={2602.19174},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2602.19174}, 
}
```

## License

The library is [Apache-2.0](https://github.com/turkic-nlp/turkicnlp/blob/main/LICENSE). Models and data are downloaded at runtime and keep their own licences; none is
part of the pip package. `nlp.license_info` lists what a pipeline uses.

- **Stanza models**: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) — managed by Stanza's own download mechanism
- **Apertium FST data**: [GPL-3.0](https://www.gnu.org/licenses/gpl-3.0.html) — downloaded separately at runtime, never bundled in the pip package
- **TurkicLex lexicon**: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) — two add-ons under GPL-3.0 and CC BY-NC-SA 4.0 are downloaded only on request ([details](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/lexicon.md#layers-and-licences))
- **Names and entity linking**: the model [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) (based on [mmBERT](https://huggingface.co/jhu-clsp/mmBERT-base), MIT), its knowledge base [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (from TurkicLex)
- **Omnilingual ASR models and code**: [Apache License 2.0](https://github.com/facebookresearch/omnilingual-asr/blob/main/LICENSE) — downloaded from Hugging Face at runtime
- **NLLB-200 model weights/tokenizer**: [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) — downloaded from Hugging Face at runtime and reused from `~/.turkicnlp/models/huggingface/` (non-commercial license terms apply)

## Development

```bash
git clone https://github.com/turkic-nlp/turkicnlp.git
cd turkicnlp
pip install -e ".[dev]"
python -m pytest        # "python -m" guarantees the pytest of the active environment
```

## Contributing

Contributions are very welcome — from checking analyses in your language to adding new components. Read
**[CONTRIBUTING.md](https://github.com/turkic-nlp/turkicnlp/blob/main/CONTRIBUTING.md)** for the development setup, how to add a language or a processor, tests, code
style and the pull-request process, and browse **[ROADMAP.md](https://github.com/turkic-nlp/turkicnlp/blob/main/ROADMAP.md)** for open tasks (items marked **S** are
good first issues). Questions are welcome on [Discord](https://discord.gg/CeVTbGpmMQ) or in
[GitHub issues](https://github.com/turkic-nlp/turkicnlp/issues).

## Acknowledgements

TurkicNLP builds on Stanza, Apertium, Universal Dependencies, Glot500, mmBERT, GlotLID, NLLB, Omnilingual ASR, Wiktextract,
UniMorph and many other projects. [Names, papers and links](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/acknowledgements.md).

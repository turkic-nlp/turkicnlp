# Supported languages and components

[← Documentation](README.md)

<p align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/f/fa/Turkic_Languages_distribution_map.png" alt="Distribution map of Turkic languages" width="700">
  <br>
  <em>Geographic distribution of Turkic languages (source: <a href="https://commons.wikimedia.org/wiki/File:Turkic_Languages_distribution_map.png">Wikimedia Commons</a>)</em>
</p>

The table below shows all supported languages with their available scripts and processor status.

**Legend:**

| Symbol | Backend | Description |
|:---:|---|---|
| ■ | Rule-based | Regex tokenizer, abbreviation lists |
| ◆ | [Apertium](https://apertium.org/) FST | Finite-state morphology via `hfst` ([GPL-3.0](https://www.gnu.org/licenses/gpl-3.0.html), downloaded separately) |
| ● | [Stanza/UD](https://stanfordnlp.github.io/stanza/) | Neural models trained on [Universal Dependencies](https://universaldependencies.org/) treebanks |
| ▲ | Custom Stanza | Custom-trained Stanza models hosted by [turkic-nlp](https://github.com/turkic-nlp/trained-stanza-models) |
| ◇ | [Glot500](https://github.com/cisnlp/Glot500) Neural | Multilingual POS tagger & dependency parser (Glot500 backbone, 15 languages) |
| ◈ | [Glot500](https://github.com/cisnlp/Glot500) Neural Morph | Multilingual morphological analyzer & lemmatizer (Glot500 backbone, 22 languages) |
| ★ | [NLLB](https://huggingface.co/facebook/nllb-200-distilled-600M) | Embeddings and machine translation via NLLB-200 |
| ◎ | [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) | Speech recognition (`SpeechRecognizer`, speech + text environment) |
| ▣ | [TurkicLex](lexicon.md) | Dictionary look-up and dictionary lemmatizer, all 24 languages |
| ○ | Planned | Implementation planned |
| — | | Not available yet |

## Oghuz Branch

| Language | Code | Script(s) | Tokenize | Morph | POS | Lemma | DepParse | NER | Embed | Translate | ASR | Lexicon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [Turkish](https://en.wikipedia.org/wiki/Turkish_language) | `tur` | Latn | ■ ● | ◆ ◈ | ● ◇ | ● ◈ ▣ | ● ◇ | ● | ★ | ★ | ◎ | ▣ |
| [Azerbaijani](https://en.wikipedia.org/wiki/Azerbaijani_language) | `aze` | Latn, Cyrl | ■▲ | ◆ ◈ | ▲ ◇ | ▲ ◈ ▣ | ▲ ◇ | — | ★ | ★ | ◎ | ▣ |
| [Iranian Azerbaijani](https://en.wikipedia.org/wiki/South_Azerbaijani_language) | `azb` | Arab | ■ | — | — | ▣ | — | — | ★ | ★ | ◎ | ▣ |
| [Turkmen](https://en.wikipedia.org/wiki/Turkmen_language) | `tuk` | Latn, Cyrl | ■▲ | ◆ ◈ | ▲ ◇ | ▲ ◈ ▣ | ▲ ◇ | — | ★ | ★ | ◎ | ▣ |
| [Gagauz](https://en.wikipedia.org/wiki/Gagauz_language) | `gag` | Latn | ■ | ◆ ◈ | ◈ | ◈ ▣ | — | — | — | — | ◎ | ▣ |

## Kipchak Branch

| Language | Code | Script(s) | Tokenize | Morph | POS | Lemma | DepParse | NER | Embed | Translate | ASR | Lexicon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [Kazakh](https://en.wikipedia.org/wiki/Kazakh_language) | `kaz` | Cyrl, Latn | ■ ● | ◆ ◈ | ● ◇ | ● ◈ ▣ | ● ◇ | ● | ★ | ★ | ◎ | ▣ |
| [Kyrgyz](https://en.wikipedia.org/wiki/Kyrgyz_language) | `kir` | Cyrl | ■ ● | ◆ ◈ | ● ◇ | ● ◈ ▣ | ● ◇ | — | ★ | ★ | ◎ | ▣ |
| [Tatar](https://en.wikipedia.org/wiki/Tatar_language) | `tat` | Cyrl, Latn | ■▲ | ◆ ◈ | ▲ ◇ | ▲ ◈ ▣ | ▲ ◇ | — | ★ | ★ | ◎ | ▣ |
| [Bashkir](https://en.wikipedia.org/wiki/Bashkir_language) | `bak` | Cyrl | ■▲ | ◆ ◈ | ▲ ◇ | ▲ ◈ ▣ | ▲ ◇ | — | ★ | ★ | ◎ | ▣ |
| [Crimean Tatar](https://en.wikipedia.org/wiki/Crimean_Tatar_language) | `crh` | Latn, Cyrl | ■ | ◆ ◈ | ◈ | ◈ ▣ | — | — | ★ | ★ | ◎ | ▣ |
| [Karakalpak](https://en.wikipedia.org/wiki/Karakalpak_language) | `kaa` | Latn, Cyrl | ■ | ◆ ◈ | ◇ ◈ | ◈ ▣ | ◇ | — | — | — | ◎ | ▣ |
| [Nogai](https://en.wikipedia.org/wiki/Nogai_language) | `nog` | Cyrl | ■ | ◆ ◈ | ◇ ◈ | ◈ ▣ | ◇  | — | — | — | ◎ | ▣ |
| [Kumyk](https://en.wikipedia.org/wiki/Kumyk_language) | `kum` | Cyrl | ■ | ◆ ◈ | ◇ ◈ | ◈ ▣ | ◇ | — | — | — | ◎ | ▣ |
| [Karachay-Balkar](https://en.wikipedia.org/wiki/Karachay-Balkar_language) | `krc` | Cyrl | ■ | ◆ ◈ | ◇ ◈ | ◈ ▣ | ◇ | — | — | — | ◎ | ▣ |

## Karluk Branch

| Language | Code | Script(s) | Tokenize | Morph | POS | Lemma | DepParse | NER | Embed | Translate | ASR | Lexicon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [Uzbek](https://en.wikipedia.org/wiki/Uzbek_language) | `uzb` | Latn, Cyrl | ■ ▲ | ◆ ◈ | ▲ ◇ | ▲ ◈ ▣ | ▲ ◇ | — | ★ | ★ | ◎ | ▣ |
| [Uyghur](https://en.wikipedia.org/wiki/Uyghur_language) | `uig` | Arab, Latn, Cyrl | ■ ● | ◆ ◈ | ● ◇ | ● ◈ ▣ | ● ◇ | — | ★ | ★ | ◎ | ▣ |

## Siberian Branch

| Language | Code | Script(s) | Tokenize | Morph | POS | Lemma | DepParse | NER | Embed | Translate | ASR | Lexicon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [Sakha (Yakut)](https://en.wikipedia.org/wiki/Sakha_language) | `sah` | Cyrl | ■ | ◆ ◈ | ◇ ◈ | ◈ ▣ | ◇ | — | — | — | ◎ | ▣ |
| [Altai](https://en.wikipedia.org/wiki/Altai_language) | `alt` | Cyrl | ■ | ◆ ◈ | ◈ | ◈ ▣ | — | — | — | — | ◎ | ▣ |
| [Tuvan](https://en.wikipedia.org/wiki/Tuvan_language) | `tyv` | Cyrl | ■ | ◆ ◈ | ◈ | ◈ ▣ | — | — | — | — | — | ▣ |
| [Khakas](https://en.wikipedia.org/wiki/Khakas_language) | `kjh` | Cyrl | ■ | ◆ ◈ | ◈ | ◈ ▣ | — | — | — | — | ◎ | ▣ |

## Oghur Branch

| Language | Code | Script(s) | Tokenize | Morph | POS | Lemma | DepParse | NER | Embed | Translate | ASR | Lexicon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [Chuvash](https://en.wikipedia.org/wiki/Chuvash_language) | `chv` | Cyrl | ■ | ◆ ◈ | ◈ | ◈ ▣ | — | — | — | — | ◎ | ▣ |

## Arghu Branch

| Language | Code | Script(s) | Tokenize | Morph | POS | Lemma | DepParse | NER | Embed | Translate | ASR | Lexicon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [Khalaj](https://en.wikipedia.org/wiki/Khalaj_language) | `klj` | Latn | ■ | ◈ | ◈ | ◈ ▣ | — | — | — | — | — | ▣ |

## Historical Languages

| Language | Code | Script(s) | Tokenize | Morph | POS | Lemma | DepParse | NER | Embed | Translate | ASR | Lexicon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [Ottoman Turkish](https://en.wikipedia.org/wiki/Ottoman_Turkish_language) | `ota` | Arab, Latn | ■ | ◈ | ◇ ◈ | ◈ ▣ | ◇ | — | — | — | — | ▣ |
| [Old Turkic](https://en.wikipedia.org/wiki/Old_Turkic_language) | `otk` | Orkh, Latn | ■ | — | — | ▣ | — | — | — | — | — | ▣ |

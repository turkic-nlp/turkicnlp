# TurkicNLP documentation

| Page | Contents |
|---|---|
| [Installation](installation.md) | `pip install turkicnlp`, requirements |
| [Quick start](quickstart.md) | first pipeline, default processors, CoNLL-U output |
| [Languages](languages.md) | what works for which of the 24 languages |
| [Architecture](architecture.md) | processors and backends, who writes which field, model folder, catalog |

| Component | Page |
|---|---|
| Tokenizer, sentence splitting, multi-word tokens | [tokenization.md](tokenization.md) |
| Lexicon (`Lexicon`, TurkicLex) | [lexicon.md](lexicon.md) |
| Morphology and lemmatization | [morphology.md](morphology.md) |
| Morpheme tokenizer (`MorphemeTokenizer`) | [morpheme-tokenizer.md](morpheme-tokenizer.md) |
| Subword tokenization (`sp_tokenize`) | [sp-tokenize.md](sp-tokenize.md) |
| Named entities (`ner`) and links to Wikidata (`nel`) | [ner-linking.md](ner-linking.md) |
| POS tagger and dependency parser (Glot500) | [pos-parsing.md](pos-parsing.md) |
| Stanza models, mixing backends | [stanza.md](stanza.md) |
| Scripts and transliteration | [scripts-transliteration.md](scripts-transliteration.md) |
| Language identification | [language-identification.md](language-identification.md) |
| Embeddings and machine translation | [embeddings-translation.md](embeddings-translation.md) |
| Speech recognition | [speech-recognition.md](speech-recognition.md) |
| LLM backend | [llm.md](llm.md) |

[Acknowledgements and references](acknowledgements.md) · [Changelog](../CHANGELOG.md) · [Roadmap](../ROADMAP.md) · [Contributing](../CONTRIBUTING.md)

## Features in detail

- **24 Turkic languages** from Turkish to Sakha, Kazakh to Uyghur
- **Script-aware from the ground up** — Latin, Cyrillic, Perso-Arabic, Old Turkic Runic
- **Automatic script detection** and bidirectional transliteration
- **[Apertium FST morphology](https://wiki.apertium.org/wiki/Turkic_languages)** for 20 Turkic languages via `pyhfst` (no system install)
- **Stanza/UD integration** — pretrained tokenization, POS tagging, lemmatization and dependency parsing via [Stanza](https://stanfordnlp.github.io/stanza/) models trained on [Universal Dependencies](https://universaldependencies.org/) treebanks (9 languages, 5 of them custom-trained), plus another NER model for Turkish and Kazakh
- **Morpheme segmentation (`MorphemeTokenizer`)** — splits words into labelled morphemes by combining Apertium and the neural analyzer (22 languages; 89% exact segmentation on a 483-word test set in 20 of them, measured with version 0.5.0)
- **Morpheme-aware subword tokenization (`sp_tokenize`)** — SentencePiece over morpheme-segmented text, for training language models (no pretrained models yet)
- **Named entities and entity linking** — people, places, organisations, events and other names in 21 languages with one mmBERT model, linked to Wikidata through TurkicLex ([details](ner-linking.md))
- **NLLB embeddings + translation backend** — sentence/document vectors and MT via [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M) (11 Turkic languages)
- **Language identification (`LanguageDetection`, GlotLID model)** — fastText-based LID with 1,000+ language labels
- **Speech recognition (`SpeechRecognizer`)** — speech-to-text for 20 Turkic languages via Meta's [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr), with output in TurkicNLP scripts and a speech → text → analysis pipeline
- **Multilingual Glot500 neural models** — POS tagging & dependency parsing (15 languages), morphological analysis & lemmatization (22 TurkicNLP languages) via shared [Glot500](https://github.com/cisnlp/Glot500) backbone
- **LLM backend** — use any LLM for morphology, NER, translation, sentiment and spelling correction in all 24 languages: a local model served with [vLLM](https://docs.vllm.ai) or [Ollama](https://ollama.com), OpenAI, Claude, or an in-process Hugging Face model ([details](llm.md))
- **Multiple backends** — choose per processor among those that support your language: rules, Apertium, Stanza, Glot500, the lexicon or an LLM
- **Lexicon (`Lexicon`)** — look-up of lemma, part of speech, translations, senses, forms and cognates in [TurkicLex](lexicon.md), and a dictionary lemmatizer for all 24 languages
- **License isolation** — library is Apache-2.0; Apertium GPL-3.0 data downloaded separately
- **Stanza-compatible API** — `Pipeline`, `Document`, `Sentence`, `Word`

## Links

| | |
|---|---|
| Paper (arXiv) | [arxiv.org/abs/2602.19174](https://arxiv.org/abs/2602.19174) |
| Code samples (Jupyter notebooks) | [turkic-nlp/turkic-nlp-code-samples](https://github.com/turkic-nlp/turkic-nlp-code-samples) |
| Datasets & models | [🤗 huggingface.co/turkicnlp](https://huggingface.co/turkicnlp) |
| Community | [Discord](https://discord.gg/CeVTbGpmMQ) |
| Planned work and known issues | [ROADMAP.md](../ROADMAP.md) |
| How to contribute | [CONTRIBUTING.md](../CONTRIBUTING.md) |

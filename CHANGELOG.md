# Changelog

All notable changes to TurkicNLP. Versions follow the numbers published on [PyPI](https://pypi.org/project/turkicnlp/).

## 0.7.0

### Added

- **Named entity recognition for 21 languages** with one mmBERT model: `Pipeline("kir", processors=["ner"])`. People, places,
  organisations, events and other names, in all scripts of the languages.
- **Entity linking, `nel`:** every name gets its Wikidata number, name and description, the same for all spellings, scripts and
  languages: *Тоқаевтың*, *Tokayev* and *Toqayev* are `Q200881`. 3.3 million entities from TurkicLex.
  `turkicnlp.entities.EntityLinker` looks up single names. [Documentation](docs/ner-linking.md)

### Changed

- **Turkish and Kazakh names come from the new model by default.** On Turkish newspaper and Wikipedia texts F1 rises from 67 to 87. Its types
  are `PER`, `LOC`, `ORG`, `EVENT` and `MISC`. The Stanza models, with the 25 types of KazNERD for Kazakh, are still there: `ner_backend="stanza"`.

## 0.6.6

### Fixed

- **Uzbek *ng* in the Common Turkic Alphabet.** It always became *ñ*: *Oʻzbekistonga* gave *Özbekistoña*. It now stays *ng*
  where it is n + g: before *a e o u* (*-ga -gan -gacha*), in *-gina* and in *bugungi, keyingi, oldingi*, and in loans (*kongress*,
  *ingliz*, *Vashington*). *dengiz*, *yangi*, *mening*, *kengash* keep *ñ*. The same holds for Cyrillic (*Ўзбекистонга*).
- **Kumyk n + *гъ* and n + *г*:** since 0.6.5, *болунгъан* gave *boluñan* and *гёрюнген* *görüñen*; now *bolunğan*, *görüngen*.
- **The letter *ӊ* (and *ӈ*) is read as *ң*.** Many Kyrgyz, Tuvan and Karakalpak websites write it; it was left as it was. In Sakha
  and Altai, whose letter is *ҥ*, all of these are read as *ҥ*. The Apertium look-up accepts them, too.

## 0.6.5

### Fixed

- **Nogai, Kumyk and Karachay-Balkar in the Common Turkic Alphabet.** Their digraphs were read letter by letter and *ё* and *ю*
  always became *yo* and *yu*: Nogai *коьрди* gave *kordi*, Kumyk *гёрдю* *gyordyu*. They now give *kördi* and *gördü*. New:
  *аь оь уь* → *ä ö ü*, *гъ* → *ğ*, *гь* → *h* (Kumyk), *къ* → *q*, *нъ* and *нг* → *ñ*, *дж* → *c*, *ў* → *w* (Karachay-Balkar).
  *ё* and *ю* are *ö* and *ü* after consonants, in Karachay-Balkar also at the beginning of a word (*юч* → *üç*); elsewhere
  they are *yö/yo* and *yü/yu*, depending on the vowels of the word.
- **Crimean Tatar Cyrillic in the Common Turkic Alphabet:** *ё* stayed Cyrillic and *ю* after a consonant became *yu*;
  *кёрди* now gives *kördi*.
- **Uyghur Latin text with *ë* is converted.** The letter of the 2008 standard (*këyin*) was left as it was in Arabic, Cyrillic and
  Common Turkic output; only *é* was known. In the test set of UD_Uyghur-UDT this affected 12 % of the words.

## 0.6.4

### Fixed

- **The conditional keeps its mood.** Apertium's `gna_cond`, `gna_cnd` and `prc_cond` (kaz *келсе*, uzb *kelsa*) were mapped
  to `VerbForm=Conv` only. They are now `Mood=Cnd|VerbForm=Conv`, as in the Kazakh, Uyghur and Uzbek treebanks; Sakha
  `ger_cond` is `Mood=Cnd|VerbForm=Vnoun`.
- **Third person verbs are singular by default.** The Apertium analysers of Kazakh, Kyrgyz, Uzbek, Karakalpak, Nogai and Altai
  give *келді* "he / they came" a plural and a singular reading of equal weight. The toolkit took the first one,
  the plural. Forms with a plural suffix stay plural.
- **The Stanza models of Azerbaijani, Uzbek, Turkmen, Tatar and Bashkir load on a new computer.** `Pipeline("aze")` downloaded
  the tokenizer only and then stopped with `Custom Stanza model not found: …/tagger.pt`. All files are now downloaded first.
- **Pronouns and nouns at the beginning of a sentence are no longer names.** Apertium lists *Ben* and *Men* as names, so Turkish
  *Ben okula gittim* and Uzbek *Men maktabga bordim* began with a `PROPN`. The first word of a sentence is now looked up in
  lower case, too.
- **Sakha (Yakut):** tiny corpus weights in the transducer outranked everything else (*мин* "I" was a noun, *аахта* "read" as well).
- Apertium look-up uses the dotless ı of the language: *Irmak* at the beginning of a sentence was unknown.
- **`MorphemeTokenizer.load()` downloads the Apertium transducer.** Before, it worked without it, and less accurately,
  unless `turkicnlp.download()` had been called.
- `MorphemeTokenizer.segment_text()` separates punctuation in Perso-Arabic script.
- **`nlp.license_info` names the licence of NLLB** (CC BY-NC 4.0, non-commercial); it said Apache-2.0.
- Old Turkic runes and Ottoman in Latin letters: words, offsets, `doc.text` and `doc.script` refer to your input, not to its
  transliteration.
- `turkicnlp.download(model_dir=...)` puts Stanza and Glot500 models into this folder, too.
- An interrupted download of an Apertium transducer is repeated; before, the pipeline kept failing until you called `download()`.
- LLM backend: works with OpenAI models that want `max_completion_tokens`.
- CoNLL-U: no empty line between the `# lang` and `# script` comments and the first sentence.
- `mwt` keeps tokens that the tokenizer has already split.
- Files of the package are read as UTF-8 on Windows, too (translation, multi-word tokens).
- Asking for a processor that a language doesn't have (`Pipeline("gag", processors=["pos"])`) names the ones that it has;
  `Pipeline(script="CTS")` is rejected with a clear message.

### Changed

- The rule-based backend of `mwt` is called `rule`; `neural` still works. Old Turkic has no `mwt` step any more: it did nothing.
- Download progress prints every percentage only once.

### Removed

- Parts that only raised `NotImplementedError`: the backends `neural` of `tokenize`, `morph`, `pos`, `lemma`, `depparse` and
  `sentiment`, and the package `turkicnlp.training`.
- Unused: `turkicnlp.utils.unicode_utils`, `ProcessorRegistry.available_for()`, `Document.script_segments` (never filled),
  empty multi-word-token files, one-off scripts that had filled the closed-class lexicons, `requirements-dev.txt`
  (use `pip install -e ".[dev]"`) and `pytest.ini` (now in `pyproject.toml`).

### Documentation

- New page about the [tokenizer](docs/tokenization.md); settings, batch and file processing, and generation of forms are described.
- Every claim was compared with the code: the morpheme tokenizer covers 22 languages, not 23 (it can't split Iranian Azerbaijani),
  the neural morphology model 22; no pretrained models exist for `sp_tokenize`; `mwt` has rules for four languages.
- The table of lexicon gains was measured again with the current data. `examples/transcribe_audio.py` is the script that the
  speech recognition page describes.

## 0.6.3

### Fixed

- **PyTorch is limited to versions below 2.16.** PyTorch 2.16.0 (17 December 2026) refuses the file format in which Stanza
  saves its models, so new installations could not load them (`UnpicklingError: Cannot use weights_only=True …`).
  `pip install -U turkicnlp` replaces PyTorch 2.16 with 2.15. Models that are already downloaded don't change.
- Documentation: the Glot500 tagger and parser are selected with `multilingual_glot500_model`.

## 0.6.2

### Changed

- **New lexicon data**: [TurkicLex release 2026-12-23](https://github.com/turkic-nlp/turkic-lex/blob/main/CHANGES.md).
  About 10,000 faulty entries are gone or repaired: foreign and English words filed as Kazakh, Karakalpak words filed as
  Uyghur, dictionary marks left on words, look-alike letters of another script, plain numbers. 45,000 unreliable
  meanings of Uyghur words are gone, too (`nc` layer).
- Files that are already installed stay in use. Get the new ones with
  `turkicnlp.download(lang, processors=["lexicon"])`; name the layers with `lexicon_layers` if you use more than `open`.

## 0.6.1

### Changed

- **`pip install turkicnlp` installs all components**, speech recognition included, on Python 3.11 – 3.14, on Linux,
  macOS and Windows, without compiling anything. The extras `all`, `asr`, `hfst`, `stanza`, `lid`, `translation` and
  `transformers` still exist but add nothing.
- **Python ≥ 3.11** is required (3.10 is no longer supported).
- **Speech recognition runs with `transformers`** (≥ 5.24) instead of `omnilingual-asr`. `SpeechRecognizer` is used as
  before and the model names stay the same, but they now stand for version 2 of the Omnilingual models: these are
  downloaded again (9.1 GB for the default model, into `~/.turkicnlp/models/huggingface/`) and their output can differ.
  Works on Windows; not on Macs with Intel processors. `low_memory` has no effect any more. The old models in
  `~/.cache/fairseq2/assets/` are not used any more.
- Apertium transducers are read with `pyhfst` instead of `hfst`, which has no builds for Python 3.13 or Windows. The
  analyses are the same; Apertium morphology now also works on Windows.
- Language identification reads the GlotLID model itself instead of using `fasttext-wheel`. The model file is no longer
  loaded into memory as a whole.
- `import turkicnlp` no longer imports torch, which took several seconds.

## 0.6.0

### Added

- **Lexicon**: `turkicnlp.Lexicon(lang)` looks up a word, in any inflected form and script, in
  [TurkicLex](https://github.com/turkic-nlp/turkic-lex): lemma, part of speech, features, translations, senses, forms,
  cognates, frequency. All 24 languages, no extra package. The data is downloaded on first use, one SQLite file per
  language and licence layer (`open` CC BY-SA 4.0 by default; `gpl` and `nc` on request), and opened in milliseconds.
- Pipeline processor `lexicon`, which attaches the entries to every word (`word.entries`).
- **Dictionary lemmatizer** (`lemma_backend="dictionary"`) for all 24 languages; the default for Iranian Azerbaijani and
  Old Turkic, which had none.
- `turkicnlp.download(lang, processors=["lexicon"], lexicon_layers=[...])`.
- `docs/` with one page per component.

### Changed

- The lexicon is used by default: Apertium takes it for words that the transducer doesn't know and prefers readings that
  dictionaries list; Stanza and Glot500 lemmas that are no words are replaced with the listed lemma; the
  `MorphemeTokenizer` uses it for words that the analysers don't explain, and works with it alone. `lexicon=False` in
  `Pipeline` or `MorphemeTokenizer`, or `TURKICNLP_LEXICON=off`, gives the behaviour of 0.5.0.
- `turkicnlp.download(lang)` also downloads the open lexicon (0.1 to 80 MB, Turkish is the largest).
- The README is shorter; its details moved to `docs/`.

## 0.5.0

### Added

- **LLM backend**: `morph=llm`, `morph=apertium_llm`, `ner=llm`, `translate=llm`, `sentiment=llm` and
  `spellcheck=llm` for all languages, through an OpenAI-compatible server (vLLM, Ollama, OpenAI, …), Claude, or an
  in-process Hugging Face model; `turkicnlp.llm.ask()`; `scripts/start_vllm_server.sh` and
  `examples/llm_backend_demo.py`.
- Automatic transliteration for input scripts that have no models (e.g. `Pipeline("uzb", script="Cyrl")`,
  Kazakh Latin): results are mapped back to the input text and offsets.
- `Pipeline.batch(texts, batch_size)` hands `batch_size` documents to each processor (`Processor.process_batch`).
- `Document.to_dict(full=True)` with sentence- and document-level annotations.
- `Pipeline(model_dir=...)` is used; `ModelRegistry.using_dir()`; `TURKICNLP_CATALOG` environment variable.
- Tokenizer: abbreviation lists (`tokenize_abbreviations=[...]` adds more), ordinals, bracket and quote splitting.
- `CHANGELOG.md`; CI runs on pushes and pull requests and runs `pytest -m "not slow"`.

### Changed

- Uzbek Latin defaults to ö, ğ, ş and ç with no orthography option. Transliteration,
  pipeline lemmas/morphemes, standalone segmentation, decoded SentencePiece text, ASR
  and translation output use these letters. Pretrained model spelling is adapted internally.
  Input may still be in the 1995 alphabet (oʻ gʻ sh ch): it is detected per text and word,
  so `shahar` and `şahar` are both read as шаҳар, while 2026-spelled `Ishoq` keeps s + h.

- **Python ≥ 3.10** is required (3.9 is no longer supported).
- **Field ownership**: each word field has one owner per pipeline (the last processor that provides it); other
  processors' values are kept in `word._provenance`, and FEATS that belong to a different UPOS are dropped. The
  default set no longer combines the Apertium analyser with the Glot500 `feats`/`lemma` steps.
- Placeholder backends are marked `IMPLEMENTED = False` and never selected automatically; `sentiment` defaults to
  `llm`. Requirements are read from the backend that actually runs.
- The packaged catalog is always used; a `catalog.json` in the model folder no longer hides it after an upgrade.
- Stanza NER always runs on the toolkit's tokens and spreads token tags over multi-word tokens.
- Tag mapping: `aor` → `Aspect=Hab|Tense=Pres`; `ind` → `Mood=Ind` on verbs and `PronType=Ind` on pronouns;
  POS tags inside derivations are no longer read as features; ota, otk and klj use the common Turkic mapping.
- Transliteration: Uzbek `сҳ` ↔ `sh`, apostrophe variants, Azerbaijani `ј`, Uyghur case and punctuation,
  Turkmen `е` → `ýe`, CTS output restricted to the Common Turkic Alphabet, all-caps words.
- NLLB translation and embeddings share one model in memory and honour `use_gpu`.
- Glot500: sentences longer than 512 subwords are processed in windows; parse trees are valid (one root, no
  cycles); lemmas keep proper-noun capitals and use Turkic-aware lowercasing; one shared backbone.
- Packaging: `setuptools>=77`, `setup.cfg`, `requirements.txt` and `requirements-all.txt` removed, tests excluded
  from wheels, development status Alpha.

### Fixed

- `Pipeline(lang)` crashed with `NotImplementedError` for crh, chv, gag, alt, tyv, kjh and klj.
- `Pipeline(lang)` without `processors` loaded everything in the catalog, NLLB, speech recognition and both morphology
  analysers included. It now loads the core set.
- The Apertium transducer was picked at random when a release has several: Karachay-Balkar loaded a romanised one, so every
  Cyrillic word came out as `X`.
- Stress accents blocked the Apertium look-up (krc *барды́*).
- Apertium tags: `<ifi>`, the past in -DI, was `Evident=Nfh` and is now `Tense=Past`; converbs, participles, verbal nouns, the
  question clitic and the copula were not mapped at all.
- NLLB translations contained HTML entities such as `&apos;`.
- Empty or whitespace-only input crashed every processor after tokenization.
- Old Turkic letters from U+10C14 onwards were shifted (𐱅𐰇𐰼𐰚 now gives `törk`).
- Character offsets were wrong after the first sentence or with leading or repeated whitespace; the Arabic
  tokenizer computed them on kashida-stripped text and split on ZWNJ and in decimals.
- 89 corrupt multi-word-token rules and the placeholder rule in every rules file.
- Ottoman Turkish used the Latin tokenizer.
- The external Apertium tagger output was never read; FST generation always returned `None`.
- Uzbek words with o‘/g‘ were analysed as proper names.
- LLM backend: invalid answers were cached; the JSON-mode fallback stopped too early and downgraded on any
  HTTP 400; one bad response broke a batch; `OPENAI_API_KEY` could be sent to other servers; keys appeared in
  `repr`; the spelling guard rejected corrections next to punctuation and collapsed whitespace; JSON braces in
  custom prompts crashed.
- GlotLID failed on text with line breaks.
- Morpheme tokenizer: `I` was lowercased to `ı` in Uzbek, Turkmen and Karakalpak; `segment(" ")` crashed;
  unbounded cache; `Kur'an'ı` split after `Kur`.
- Downloads: interrupted downloads counted as complete; Stanza models were downloaded before checking that Stanza
  is installed.
- CoNLL-U: `Script=` was duplicated; newlines in sentences produced invalid files; the reader failed on a
  non-integer HEAD, dropped a BOM line and leaked an unclosed multi-word token into the next sentence.
- Stanza changed the global `stanza` logging level; model caches had no locks.
- `split_audio` returned a zero-length segment for empty audio.

## 0.4.0

- Speech recognition with Omnilingual ASR (`SpeechRecognizer`, `Pipeline.from_audio`).

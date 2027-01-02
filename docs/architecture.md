# Architecture, processors and models

[← Documentation](README.md)

TurkicNLP follows Stanza's modular pipeline design:

```
Pipeline("tur", processors=["tokenize", "morph", "pos", "ner", "depparse"])
    │
    ▼
  Document ─── text: "Ben okula vardım"
    │
    ├── script_detect    → script = "Latn"
    ├── tokenize         → sentences, tokens, words
    ├── morph (Apertium) → lemma, pos, feats
    ├── pos (Stanza)     → UPOS, XPOS, feats (owns these fields)
    ├── ner (mmBERT)     → BIO tags and entity spans
    └── depparse         → head, deprel
    │
    ▼
  Document ─── annotated with all layers
```

```
Pipeline("sah", processors=["tokenize", "morph_neural"])
    │
    ▼
  Document ─── text: "Мин оскуолаҕа бардым"
    │
    ├── script_detect          → script = "Cyrl"
    ├── tokenize               → sentences, tokens, words
    └── morph_neural (Glot500) → upos, feats, lemma
    │
    ▼
  Document ─── annotated with morphological analysis
```

```
Pipeline("azb", processors=["embeddings", "translate"], translate_tgt_lang="eng")
    │
    ▼
  Document ─── text: "من کتاب اوخویورام"
    │
    ├── script_detect          → script = "Arab"
    ├── embeddings (NLLB)      → sentence/document vectors
    └── translate (NLLB)       → sentence/document translation
           (src resolved from FLORES map: azb -> azb_Arab,
            tgt resolved from ISO-3: eng -> eng_Latn)
    │
    ▼
  Document ─── annotated with all layers
```

## Processors and backends

Use these names in `Pipeline(lang, processors=[...])`; pick a backend with `<name>_backend="..."` and pass options
as `<name>_<option>=...` (e.g. `translate_tgt_lang="eng"`). Dependencies are added automatically.

| Processor | Backends (default first where the catalog has several) | Adds | Loaded by default |
|---|---|---|---|
| [`tokenize`](tokenization.md) | `stanza`, `rule`, `rule_arabic` | sentences, tokens, words | ✓ |
| [`mwt`](tokenization.md#multi-word-tokens) | `rule`, `stanza` | multi-word token expansion | – (part of `tokenize=stanza`) |
| `morph` | `apertium`, `llm`, `apertium_llm` | lemma, UPOS, feats (Apertium / LLM / Apertium + LLM choice) | ✓ (`apertium`) |
| `morph_neural` | `multilingual_glot500_morph` | UPOS, feats, lemma | ✓ if no `morph` |
| `pos` | `stanza`, `multilingual_glot500_model` | UPOS; `stanza` also XPOS and feats | ✓ |
| `feats` | `multilingual_glot500_morph` | UD features | ✓ |
| `lemma` | `stanza`, `multilingual_glot500_morph`, `dictionary` ([TurkicLex](lexicon.md)) | lemma | ✓ |
| `lexicon` | `turkiclex` | `word.entries`: dictionary entries of every word | – |
| `depparse` | `stanza`, `multilingual_glot500_model` | head, deprel | ✓ |
| [`ner`](ner-linking.md) | `mmbert` (21 languages), `stanza` (tur, kaz), `llm` (all) | BIO tags, entity spans | ✓ for tur and kaz |
| [`nel`](ner-linking.md) | `wikidata` (21 languages) | Wikidata number, name and description of every entity | – |
| `embeddings` | `nllb` | sentence/document vectors | – |
| `translate` | `nllb`, `llm` | sentence/document translation | – |
| `sentiment` | `llm` | sentence sentiment label | – |
| `spellcheck` | `llm` | `sentence.correction`, `doc.corrected_text` | – |
| `sp_tokenize` | `sentencepiece` | `sp_tokens`, `sp_ids` | – |
| `asr` | Omnilingual ASR (via `Pipeline.from_audio`) | transcript | – |

`turkicnlp.list_processors("kaz")` lists what the catalog offers for a language; the `llm` backends work for every
language and are not listed there, nor are the rule-based tokenizers of languages whose default is `stanza`.
`sentiment` and `spellcheck` have no other backend than `llm`. If a language has no backend for a processor, the
pipeline says so and lists what there is: Gagauz has no `pos`, for example, but `morph` and `morph_neural`
give it parts of speech.

**Which processor writes which field.** Each word field has one owner per pipeline: the last processor in
execution order that provides it (`pos` owns UPOS/XPOS, `feats` FEATS, `lemma` LEMMA, `depparse` HEAD/DEPREL; a
full analyser such as `morph` owns the fields that no later step provides). In the default Turkish pipeline
(`morph`, `pos`, `lemma`, `depparse`) Stanza therefore provides UPOS, FEATS and LEMMA. What other processors wrote
is kept per word in `word._provenance` (e.g. `word._provenance["morph"]` holds the Apertium lemma, UPOS and FEATS),
and FEATS from a different processor than UPOS are dropped for a word when that processor's own UPOS disagrees.
When `morph=apertium` is in the default set, the Glot500 `feats`/`lemma` steps of the same language are left out.

**Lexicon.** `morph`, `morph_neural` and `lemma` check their output against the [TurkicLex lexicon](lexicon.md) of the
language. It is downloaded once, with the models; `Pipeline(..., lexicon=False)` switches it off.

**Scripts without models.** If a language has no models for the input script (e.g. Uzbek Cyrillic, Kazakh
Latin), the pipeline transliterates the text to the script that has them and maps the results back: word texts and
character offsets refer to the original input, lemmas are transliterated back, and `doc._model_text` holds the
transliterated text. Two scripts have no way back, Old Turkic runes and Ottoman in Latin letters: there the lemmas
stay in the script of the models (Latin and Perso-Arabic).

## Key Abstractions

- **Document** → Sentence → Token → Word hierarchy (maps to CoNLL-U)
- **Processor** ABC with `PROVIDES`, `REQUIRES`, `NAME` class attributes
- **Pipeline** orchestrator with dependency resolution and script-aware model loading
- **ProcessorRegistry** for pluggable backends (rules, Apertium, Stanza, Glot500, TurkicLex, NLLB, LLM)
- **ModelRegistry** with the model catalog and the local folder `~/.turkicnlp/models/`
- **NLLB FLORES language map** for ISO-3 to NLLB code resolution in translation (e.g. `tuk` -> `tuk_Latn`)

## Model Storage Layout

```
~/.turkicnlp/models/
├── kaz/
│   ├── Cyrl/
│   │   └── morph/apertium/    ← GPL-3.0 (downloaded separately)
│   │       ├── kaz.automorf.hfst
│   │       ├── LICENSE
│   │       └── metadata.json
│   ├── lexicon/               ← TurkicLex (CC BY-SA 4.0; downloaded separately)
│   │   └── kaz.lexicon.open.sqlite
│   └── ...
├── tur/
│   └── Latn/
│       └── ...
├── multilingual/
│   ├── multilingual_pos_depparse_glot500.pt  ← POS/DepParse checkpoint
│   ├── multilingual_morph_glot500.pt         ← Morph analyzer checkpoint
│   ├── turkic-news-ner-mmbert-v0.1.0/        ← names, shared by 21 languages
│   └── turkic-news-linker-v0.1.0/            ← entity linker and its knowledge base (CC BY-SA 4.0)
├── huggingface/
│   ├── cis-lmu--glot500-base/            ← Shared Glot500 backbone
│   │   ├── config.json
│   │   ├── model.safetensors
│   │   └── ...
│   └── facebook--nllb-200-distilled-600M/
│       ├── config.json
│       ├── model.safetensors (or pytorch_model.bin)
│       ├── tokenizer.json
│       └── ...
├── stanza/                    ← official Stanza models
└── stanza_custom/             ← Stanza models trained by turkic-nlp (aze, uzb, tuk, tat, bak)
```

Notes:
- Omnilingual ASR models are kept under `~/.turkicnlp/models/huggingface/` too; they are downloaded when speech is recognized for the first time, not by `turkicnlp.download()`.
- NLLB embeddings and translation use a shared Hugging Face model under `~/.turkicnlp/models/huggingface/`.
- The NLLB model is downloaded once and reused across supported Turkic languages.
- The Glot500 backbone is shared between the POS/DepParse and Morph analyzer models under `~/.turkicnlp/models/huggingface/`.
- Unlike Apertium/Stanza components, NLLB and Glot500 artifacts are not duplicated per language/script directory.

## Model Catalog and Apertium Downloads

TurkicNLP uses a model catalog to define download sources per language/script/processor. The catalog lives in:

- `turkicnlp/resources/catalog.json` (packaged default)
- Your own file instead: environment variable `TURKICNLP_CATALOG`

For each language and script, the catalog lists the available processors, their backends, the default backend and
the download source. `turkicnlp.download()` reads it and fetches what is missing: precompiled Apertium `.hfst`
transducers from the [turkic-nlp/apertium-data](https://github.com/turkic-nlp/apertium-data) releases (built by CI
from the upstream Apertium repositories), custom Stanza and Glot500 checkpoints from
[turkic-nlp/trained-stanza-models](https://github.com/turkic-nlp/trained-stanza-models/releases), and Hugging Face
models (Glot500 backbone, NLLB). The entry `lexicon` of a language names the
[TurkicLex](https://github.com/turkic-nlp/turkic-lex) files, one per licence layer. When a release contains several transducers (e.g. `krc@Seegmiller`, `uzb_guesser`),
the main `<lang>.automorf.hfst` is used.

## Settings

All models and resources are downloaded into `~/.turkicnlp/models`. To use another folder, set the environment variable
or pass `model_dir` to both `turkicnlp.download()` and `Pipeline`.

| Environment variable | Effect |
|---|---|
| `TURKICNLP_MODELS_DIR` | folder for models and data instead of `~/.turkicnlp/models` |
| `TURKICNLP_CATALOG` | a catalog file to use instead of the packaged one |
| `TURKICNLP_LEXICON=off` | processors don't use the [lexicon](lexicon.md) |
| `TURKICNLP_LLM_MODEL`, `TURKICNLP_LLM_BASE_URL`, `TURKICNLP_LLM_API_KEY` | defaults of the [LLM backend](llm.md) |

`use_gpu=True` in `Pipeline` runs Stanza, Glot500, mmBERT and NLLB on a GPU (all but Stanza also on Apple's `mps`).

`nlp.license_info` gives the licence of every component of a pipeline.

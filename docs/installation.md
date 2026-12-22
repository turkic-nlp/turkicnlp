# Installation

[← Documentation](README.md)

**Requirements:** Python 3.10 – 3.12.

TurkicNLP has a small core and optional extras for each group of components:

```bash
pip install turkicnlp                    # core — tokenization, lexicon and dictionary lemmatizer, transliteration, CoNLL-U I/O
pip install "turkicnlp[hfst]"           # + Apertium FST morphology (Linux and macOS only)
pip install "turkicnlp[stanza]"         # + Stanza neural models (tokenize, POS, lemma, depparse, NER)
pip install "turkicnlp[lid]"            # + Language detection (GlotLID model; FastText + HF weights)
pip install "turkicnlp[translation]"    # + NLLB embeddings and machine translation
pip install "turkicnlp[transformers]"   # + Glot500 multilingual POS/DepParse/Morph models
pip install "turkicnlp[all]"            # all text components above (Linux and macOS only)
pip install "turkicnlp[asr]"            # + speech recognition (Omnilingual ASR) — see below, use a separate environment
pip install "turkicnlp[dev]"            # development tools (pytest, black, ruff, mypy)
```

## Choosing an environment: text-only vs. speech + text

Speech recognition is built on [`omnilingual-asr`](https://github.com/facebookresearch/omnilingual-asr), whose
dependency `fairseq2` pins `torch==2.8`, `numpy<2` and `huggingface_hub<1`, and therefore `transformers` 4.x.
All other TurkicNLP components also work with these versions, so there are two tested setups:

| | Text environment | Speech + text environment |
|---|---|---|
| Extras | `[all]` | `[all,asr]` |
| Use it for | all text components | speech recognition **and** all text components |
| Python | 3.10 – 3.12 | 3.10 – 3.12 |
| torch / torchaudio | 2.10 / – | 2.8 / 2.8 |
| numpy | 2.x | 1.26 |
| transformers / huggingface_hub | 5.x / 1.x | 4.57 / 0.36 |
| stanza | 1.11 | 1.11 |
| Exact versions | [`requirements/lock-text.txt`](../requirements/lock-text.txt) | [`requirements/lock-speech.txt`](../requirements/lock-speech.txt) |

> ⚠️ Do not add `[asr]` to an existing text environment: it downgrades torch, numpy and huggingface_hub,
> which breaks `transformers` 5.x. Create a fresh environment instead.

### Text environment

```bash
python3 -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install "turkicnlp[all]"          # from PyPI
# or, from a clone of this repository:
pip install -e ".[all]"
```

### Speech + text environment

System requirements: `libsndfile` and a C++ compiler with CMake (`kenlm`, a dependency of `omnilingual-asr`, is compiled from source).

```bash
# macOS
brew install libsndfile cmake
# Ubuntu / Debian
sudo apt-get install libsndfile1 cmake build-essential

python3.10 -m venv venv-asr
source venv-asr/bin/activate
pip install --upgrade pip
pip install "turkicnlp[all,asr]"      # from PyPI
# or, from a clone of this repository:
pip install -e ".[all,asr]"
```

### Reproducing the tested versions

The lock files pin every package of the two tested environments (Python 3.10, macOS arm64):

```bash
pip install -r requirements/lock-text.txt   && pip install -e .   # text environment
pip install -r requirements/lock-speech.txt && pip install -e .   # speech + text environment
```

### Version constraints and known issues

- **Stanza < 1.12.** The custom Azerbaijani, Uzbek, Turkmen, Tatar and Bashkir Stanza models were trained with Stanza 1.11;
  Stanza 1.15 fails to load their parsers (`size mismatch for deprel.scorer`). The extras enforce `stanza>=1.8,<1.12`.
- **sentencepiece** is needed to build the Glot500 (XLM-R) tokenizer with `transformers` 4.x; it is included in the
  `[transformers]`, `[translation]` and `[all]` extras.
- **torchaudio 2.8.** `omnilingual-asr` does not pin torchaudio; newer versions fail to load against torch 2.8
  (`Symbol not found: _torch_library_impl`). The `[asr]` extra pins `torchaudio>=2.8,<2.9`.
- **`kenlm` build fails on macOS with `'climits' file not found`.** A stale
  `/Library/Developer/CommandLineTools/usr/include/c++/v1` left by an old Command Line Tools install shadows the SDK's C++ headers.
  Either remove it once:
  ```bash
  sudo mv /Library/Developer/CommandLineTools/usr/include/c++ /Library/Developer/CommandLineTools/usr/include/c++.old
  ```
  or point the compiler at the SDK headers for the install:
  ```bash
  export CXXFLAGS="-nostdinc++ -isystem $(xcrun --show-sdk-path)/usr/include/c++/v1"
  export CMAKE_POLICY_VERSION_MINIMUM=3.5      # kenlm's CMakeLists predates CMake 4
  pip install -e ".[all,asr]"
  ```
- **Memory for speech recognition.** `omniASR_LLM_1B` (9 GB checkpoint) runs in about 6 GB of RAM with the default
  low-memory loading (memory-mapped checkpoint, bfloat16 weights). For smaller machines use `omniASR_LLM_300M`
  or a CTC model (`omniASR_CTC_300M`, 1.3 GB).

Open issues of the components themselves (e.g. low Apertium coverage for some languages) are tracked in
[ROADMAP.md → Known issues](../ROADMAP.md#2-known-issues).

## Verify the installation

```python
import turkicnlp

# Core (no downloads)
from turkicnlp.scripts import Script
from turkicnlp.scripts.transliterator import Transliterator
print(Transliterator("kaz", Script.CYRILLIC, Script.LATIN).transliterate("Қазақстан"))   # Qazaqstan

# Text components (downloads models on first use)
nlp = turkicnlp.Pipeline("kaz", processors=["tokenize", "pos", "lemma", "depparse"])
doc = nlp("Мен мектепке бардым.")
print([(w.text, w.upos, w.lemma) for w in doc.words])
# [('Мен', 'PRON', 'мен'), ('мектепке', 'NOUN', 'мектеп'), ('бардым', 'VERB', 'бар'), ('.', 'PUNCT', '.')]

# Speech environment only
print(turkicnlp.list_asr_languages(check_model=True))   # {'tur': {'Latn': 'tur_Latn'}, 'aze': {...}, ...}
```

## Platform compatibility

Installation tests run on every push and pull request and nightly, across all combinations of OS, Python version and install extra below; the test suite (`pytest -m "not slow"`) runs on Ubuntu and macOS (see [CI workflow](https://github.com/turkic-nlp/turkicnlp/actions/workflows/test-installation.yml)).

| Extra | Ubuntu 22.04 / 24.04 | macOS 14 / 15 | Windows 2025 |
|---|---|---|---|
| base | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 |
| `[hfst]` | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 | ❌ not available |
| `[stanza]` | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 |
| `[lid]` | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 |
| `[transformers]` | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 |
| `[translation]` | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 |
| `[all]` | ✅ 3.9 – 3.12 | ✅ 3.9 – 3.12 | ❌ not available |
| `[asr]` | not yet in CI | ✅ 3.10 (manually tested) | not tested |

> **Windows users:** the `hfst` Python package has no published wheels for Python 3.7 or later on Windows — this is an upstream limitation with no current workaround. All features except Apertium FST morphology work normally on Windows; use `turkicnlp[stanza]` or `turkicnlp[translation]` instead. If you need Apertium FST morphology on Windows, the recommended approach is [Windows Subsystem for Linux (WSL)](https://wiki.apertium.org/wiki/Apertium_on_Windows), where `hfst` installs normally.

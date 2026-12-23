# Installation

[← Documentation](README.md)

```bash
pip install turkicnlp
```

This installs all components, on Python 3.11 or later, on Linux, macOS and Windows. Models and data are not part
of the package: they are downloaded when you use them for the first time, or with `turkicnlp.download("kaz")`.

A virtual environment keeps the packages apart from your other projects:

```bash
python3 -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install turkicnlp
```

The commands of earlier versions (`turkicnlp[all]`, `turkicnlp[asr]`, …) still work and install the same.

## Verify the installation

```python
import turkicnlp

# No downloads needed
from turkicnlp.scripts import Script
from turkicnlp.scripts.transliterator import Transliterator
print(Transliterator("kaz", Script.CYRILLIC, Script.LATIN).transliterate("Қазақстан"))   # Qazaqstan

# Downloads models on first use
nlp = turkicnlp.Pipeline("kaz", processors=["tokenize", "pos", "lemma", "depparse"])
doc = nlp("Мен мектепке бардым.")
print([(w.text, w.upos, w.lemma) for w in doc.words])
# [('Мен', 'PRON', 'мен'), ('мектепке', 'NOUN', 'мектеп'), ('бардым', 'VERB', 'бар'), ('.', 'PUNCT', '.')]
```

## Notes

- **Python 3.10** is not supported since 0.6.1. Version 0.6.0 is the last one that works with it.
- **Macs with Intel processors:** use Python 3.11 or 3.12. PyTorch has no newer builds for them. An older `transformers`
  is installed there, which has no speech recognition; the other components work.
- **PyTorch stays below 2.16** (since 0.6.3), because newer versions refuse the file format of the Stanza models. If you have
  0.6.2 or earlier and get `UnpicklingError: Cannot use weights_only=True …`, upgrade TurkicNLP or run
  `pip install "torch<2.16"`.
- **Stanza stays below 1.12**, because newer versions can't load the custom Azerbaijani, Uzbek, Turkmen, Tatar and
  Bashkir models.
- **Memory:** the default speech model needs about 6 GB of RAM. [Smaller models](speech-recognition.md#models-and-memory)
  are available.
- **Exact versions** of a tested environment are in [`requirements/lock.txt`](../requirements/lock.txt).
- [Automatic tests](https://github.com/turkic-nlp/turkicnlp/actions/workflows/test-installation.yml) install the package
  every night on Linux, macOS and Windows.

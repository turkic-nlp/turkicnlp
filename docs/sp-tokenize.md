# Morpheme-aware subword tokenization (sp_tokenize)

[← Documentation](README.md)

`sp_tokenize` encodes text with a SentencePiece model trained on morpheme-segmented text. Input words are segmented
with the [`MorphemeTokenizer`](morpheme-tokenizer.md) first, so pieces do not cross morpheme boundaries. It adds `sp_tokens` and `sp_ids` to
every sentence. **There are no pretrained models yet** ([ROADMAP.md](../ROADMAP.md#5-tokenization-for-language-models)): train one on your
corpus first.

```python
from pathlib import Path

import sentencepiece as spm
from turkicnlp.tools.annotate_corpus import MorphemeAnnotator

boundary = "│"                 # any character that your corpus doesn't have
MorphemeAnnotator("kaz", boundary=boundary).annotate_file(Path("corpus.txt"), Path("annotated.txt"))
spm.SentencePieceTrainer.train(input="annotated.txt", model_prefix="sp_kaz", vocab_size=16000,
                               user_defined_symbols=[boundary])
```

Then pass its path:

```python
import turkicnlp

nlp = turkicnlp.Pipeline(
    "kaz",
    processors=["tokenize", "sp_tokenize"],
    sp_tokenize_model_path="sp_kaz.model",
    sp_tokenize_boundary="│",          # the same as in training
)
doc = nlp("Мен мектептерімізден оқыдым")
print(doc.sentences[0].sp_tokens)
```

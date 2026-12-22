# Morpheme-aware subword tokenization (sp_tokenize)

[← Documentation](README.md)

`sp_tokenize` encodes text with a SentencePiece model trained on morpheme-segmented text. Input words are segmented
with the `MorphemeTokenizer` first, so pieces do not cross morpheme boundaries. It adds `sp_tokens` and `sp_ids` to
every sentence. Pretrained models are not released yet ([ROADMAP.md](../ROADMAP.md#5-tokenization-for-language-models));
train one on your corpus with `turkicnlp/tools/annotate_corpus.py` + SentencePiece and pass its path:

```python
import turkicnlp

nlp = turkicnlp.Pipeline(
    "kaz",
    processors=["tokenize", "sp_tokenize"],
    sp_tokenize_model_path="models/sp/sp_kaz.model",
)
doc = nlp("Мен мектептерімізден оқыдым")
print(doc.sentences[0].sp_tokens)
```

# Quick start

[← Documentation](README.md)

```python
import turkicnlp

# Download models for a language
turkicnlp.download("kaz")

# Build a pipeline
nlp = turkicnlp.Pipeline("kaz", processors=["tokenize", "pos", "lemma", "ner", "depparse"])

# Process text
doc = nlp("Мен мектепке бардым")

# Access annotations
for sentence in doc.sentences:
    for word in sentence.words:
        print(f"{word.text}\t{word.lemma}\t{word.upos}\t{word.feats}")

# Export to CoNLL-U
print(doc.to_conllu())
```

`turkicnlp.Pipeline("kaz")` without `processors=` loads the default set for the language: the tokenizer and the
morphology, POS, lemma, feature, parsing and NER processors listed in the catalog (Apertium morphology is preferred
over the neural analyzer when both exist). Processors that download large models or need an extra environment —
`translate`, `embeddings`, `sp_tokenize`, `asr` — are loaded only when you name them. See
[Processors and backends](architecture.md#processors-and-backends) for all names.

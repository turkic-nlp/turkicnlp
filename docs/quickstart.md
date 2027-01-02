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
morphology, POS, lemma, feature, parsing and (for Turkish and Kazakh) NER processors listed in the catalog (Apertium morphology is preferred
over the neural analyzer when both exist). Processors that download large models —
`translate`, `embeddings`, `sp_tokenize`, `asr`, `nel`, and `ner` for the other languages — and `lexicon`, `sentiment` and `spellcheck` are loaded only when you
name them. See
[Processors and backends](architecture.md#processors-and-backends) for all names.

## What a document contains

```python
word = doc.words[1]
word.text, word.lemma, word.upos, word.feats       # morphology
word.head, word.deprel                             # dependency tree, head 0 is the root
word.start_char, word.end_char                     # position in the input text
doc.entities                                       # names, with .text and .type; with "nel" also .wikidata and .name
doc.to_dict(full=True)                             # everything but embeddings, e.g. for JSON
```

## Files and several texts

```python
docs = nlp.batch(["Бірінші мәтін.", "Екінші мәтін."])         # a list of documents
nlp.process_file("input.txt", "output.conllu")                # output_format="json" for JSON

from turkicnlp.utils.conllu import read_conllu, write_conllu

documents = read_conllu("treebank.conllu")
write_conllu(doc, "output.conllu")
```

`batch` is a convenience: the texts are processed one after another.

## What is available

```python
turkicnlp.list_languages()            # all languages with scripts and processors
turkicnlp.list_processors("kaz")      # processors and backends of one language
```

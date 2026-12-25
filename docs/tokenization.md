# Tokenizer

[← Documentation](README.md)

The tokenizer splits text into sentences, tokens and words. Every pipeline needs it, so it is added automatically.

| Backend | Languages | |
|---|---|---|
| `rule` | all in Latin or Cyrillic script | rules and abbreviation lists, no download |
| `rule_arabic` | Uyghur, Ottoman Turkish, Iranian Azerbaijani | the same for Perso-Arabic script |
| `stanza` | 9 | neural, trained on treebanks ([details](stanza.md)); also splits multi-word tokens |

`stanza` is the default where it exists. The rules start at once and download nothing:

```python
import turkicnlp

nlp = turkicnlp.Pipeline("kaz", processors=["tokenize"], tokenize_backend="rule")
doc = nlp("Проф. Әлиев Алматыда тұрады. Ол 1. сыныпта оқиды... «Жақсы!» деді.")
for sentence in doc.sentences:
    print([t.text for t in sentence.tokens])
# ['Проф.', 'Әлиев', 'Алматыда', 'тұрады', '.']
# ['Ол', '1.', 'сыныпта', 'оқиды', '...']
# ['«', 'Жақсы', '!', '»', 'деді', '.']
```

`start_char` and `end_char` of tokens and words are positions in the text you passed. More abbreviations, for `rule`:
`tokenize_abbreviations=["қ."]`.

The rules for Perso-Arabic script remove kashida and direction marks from the word and write `أ إ آ` as `ا`; the
positions still point to the original.

## Multi-word tokens

Some tokens consist of several syntactic words: Turkish *doğrudur* is *doğru* + *dur*. The Stanza tokenizer splits them.
After the rule-based tokenizer, the processor `mwt` does so with a list of splits taken from the Universal Dependencies
treebanks: 3,898 for Turkish, 303 for Ottoman Turkish, 33 for Kazakh and 22 for Kyrgyz. For other languages it does nothing.

```python
nlp = turkicnlp.Pipeline("tur", processors=["tokenize", "mwt"], tokenize_backend="rule")
print([(t.text, [w.text for w in t.words]) for t in nlp("Bu doğrudur.").sentences[0].tokens])
# [('Bu', ['Bu']), ('doğrudur', ['doğru', 'dur']), ('.', ['.'])]
```

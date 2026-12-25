# Language identification

[← Documentation](README.md)

```python
import turkicnlp

lid = turkicnlp.LanguageDetection()  # defaults to all Turkic languages supported by TurkicNLP
labels, probs = lid.predict("salam, hemmelere!", k=3)
print(labels, probs)

# Limit to specific labels
limited = turkicnlp.LanguageDetection(
    languages=[
        "__label__eng_Latn",
        "__label__tur_Latn",
        "__label__kaz_Cyrl",
    ]
)
print(limited.predict("Merhaba dünya!", k=1))
```

`predict()` returns the `k` most likely labels and their probabilities. A label is a language code with a script, e.g.
`__label__kaz_Cyrl`; Uzbek and Azerbaijani have the codes `uzn` and `azj`, but `uzb` and `aze` are accepted, too. By default
only the Turkic labels compete with each other, so text in another language also gets a Turkic label: pass `languages=[...]`
with all the languages that can occur. `lid.available_labels()` lists the labels in use.

The model ([GlotLID](https://huggingface.co/cis-lmu/glotlid) v3) is downloaded on first use.

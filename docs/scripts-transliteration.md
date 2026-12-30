# Scripts and transliteration

[← Documentation](README.md)

## Multi-Script Support

```python
import turkicnlp

nlp = turkicnlp.Pipeline("kaz")

# Kazakh — auto-detects Cyrillic vs Latin
doc = nlp("Мен мектепке бардым")    # Cyrillic
doc = nlp("Men mektepke bardym")     # Latin

# Explicit script selection
nlp_cyrl = turkicnlp.Pipeline("kaz", script="Cyrl")
nlp_latn = turkicnlp.Pipeline("kaz", script="Latn")

```

The Kazakh models are Cyrillic: Latin input is transliterated for them, and the results are mapped back to your text.
This happens by itself; `transliterate_to="Cyrl"` names the script of the models explicitly.

## Uyghur (Perso-Arabic)

```python
nlp_ug = turkicnlp.Pipeline("uig", script="Arab")
doc = nlp_ug("مەن مەكتەپكە باردىم")
```

## Uzbek Latin defaults

Uzbek Latin uses **ö, ğ, ş, ç** throughout the toolkit, without an orthography argument.
For example, Cyrillic `Ўзбекистон шаҳарлари` transliterates to `Özbekiston şaharlari`.
Input may be in either alphabet: text in the 1995 spelling (`oʻ gʻ sh ch`) is detected and
converted, so `Toshkent shahri` and `Toşkent şahri` both give `Тошкент шаҳри`. In 2026-spelled
text, `sh` is separate s + h (`Ishoq` → `Исҳоқ`); `sʼh` is always s + h. When a word gives no
clue, the rest of the text decides.
`ng` and the tutuq apostrophe are unchanged between Latin and Cyrillic. In the Common Turkic Alphabet, `ng` is
`ñ` where it is one sound (`dengiz` → `deñiz`) and stays `ng` where it is n + g (`Oʻzbekistonga` → `Özbekistonga`,
`bugungi`, `kongress`). The rule goes by the letters around it and short word lists, so a rare word can be wrong.

Use the same alphabet with `Pipeline("uzb")`, `MorphemeTokenizer(lang="uzb")`, ASR,
and Uzbek translation output. Existing pretrained models and lexical resources retain their
training spelling internally; adapters convert input and generated lemmas, morphemes and text
automatically. Pipeline surface text and character offsets still refer to your original input.
SentencePiece pieces and IDs retain the model vocabulary spelling; `decode()` returns the new
letters. Raw ASR `model_text` likewise preserves the model output for inspection.

## Transliteration

The `Transliterator` class converts text between scripts for any supported language pair:

```python
from turkicnlp.scripts import Script
from turkicnlp.scripts.transliterator import Transliterator

# Kazakh Cyrillic → Latin (2021 official alphabet)
t = Transliterator("kaz", Script.CYRILLIC, Script.LATIN)
print(t.transliterate("Қазақстан Республикасы"))
# → Qazaqstan Respublikasy

# Uzbek Latin → Cyrillic
t = Transliterator("uzb", Script.LATIN, Script.CYRILLIC)
print(t.transliterate("Özbekiston Respublikasi"))
# → Ўзбекистон Республикаси

# Uyghur Perso-Arabic → Latin (ULY)
t = Transliterator("uig", Script.PERSO_ARABIC, Script.LATIN)
print(t.transliterate("مەكتەپ"))
# → mektep

# Azerbaijani Latin → Cyrillic
t = Transliterator("aze", Script.LATIN, Script.CYRILLIC)
print(t.transliterate("Azərbaycan"))
# → Азәрбајҹан

# Turkmen Latin → Cyrillic
t = Transliterator("tuk", Script.LATIN, Script.CYRILLIC)
print(t.transliterate("Türkmenistan"))
# → Түркменистан

# Tatar Cyrillic → Latin (Zamanälif)
t = Transliterator("tat", Script.CYRILLIC, Script.LATIN)
print(t.transliterate("Татарстан Республикасы"))
# → Tatarstan Respublikası
```

### Common Turkic Script (CTS)

Every supported language except Old Turkic (23 languages) can be converted to the [Common Turkic Alphabet](https://en.wikipedia.org/wiki/Common_Turkic_alphabet) — a unified (34 letters) Latin-based script designed for cross-language interoperability across the Turkic family. Turkish, which already uses a CTS-compatible alphabet, converts with no changes to most letters:

```python
from turkicnlp.scripts import Script
from turkicnlp.scripts.transliterator import Transliterator

# Turkish Latin → CTS (near-identical alphabets)
t = Transliterator("tur", Script.LATIN, Script.COMMON_TURKIC)
print(t.transliterate("Türkçe güzel bir dil"))
# → Türkçe güzel bir dil

# Other languages gain a shared representation
t = Transliterator("kaz", Script.CYRILLIC, Script.COMMON_TURKIC)
print(t.transliterate("Қазақстан"))
# → Qazaqstan

t = Transliterator("aze", Script.LATIN, Script.COMMON_TURKIC)
print(t.transliterate("Azərbaycan dili"))
# → Azärbaycan dili

t = Transliterator("tuk", Script.LATIN, Script.COMMON_TURKIC)
print(t.transliterate("Türkmen dili baýdyr"))
# → Türkmen dili baydır
```

The letter for *ñ* is read in all its Cyrillic forms: many Kyrgyz, Tuvan and Karakalpak websites write `ӊ` or `ӈ` for
`ң`, and both give `ñ` (`жаӊы` → `cañı`).

### Old Turkic Runic Script

TurkicNLP supports transliteration of [Old Turkic runic inscriptions](https://en.wikipedia.org/wiki/Old_Turkic_script) (Orkhon-Yenisei script, Unicode block U+10C00–U+10C4F) to Latin:

```python
from turkicnlp.scripts import Script
from turkicnlp.scripts.transliterator import Transliterator

t = Transliterator("otk", Script.OLD_TURKIC_RUNIC, Script.LATIN)

# Individual runic characters
print(t.transliterate("\U00010C45\U00010C07\U00010C3C\U00010C1A"))  # 𐱅𐰇𐰼𐰚
# → törk  (Türk)

# The transliterator maps each runic character to its standard
# Turkological Latin equivalent, handling both Orkhon and Yenisei
# variant forms (e.g., separate glyphs for consonants with
# back vs. front vowel contexts).
```

## Transliteration Support

Script conversion is available for all multi-script languages, in both directions except for Ottoman and Old Turkic. The transliterator uses a greedy longest-match algorithm with per-language mapping tables and rules for letters whose value depends on their position. In Kumyk, *ю* and *ё* at the beginning of a word are read *yü*/*yu* and *yö*/*yo* by the other vowels of the word; a word that gives no clue, such as *юз* 'hundred', becomes *yuz* instead of *yüz*.

| Language | Direction | Scripts | Standard |
|---|---|---|---|
| Kazakh | ↔ Bidirectional | Cyrillic ↔ Latin | 2021 official Latin alphabet |
| Uzbek | ↔ Bidirectional | Cyrillic ↔ Latin | 2026 Latin alphabet (1995 spelling accepted as input) |
| Azerbaijani | ↔ Bidirectional | Cyrillic ↔ Latin | 1991 official Latin alphabet |
| Tatar | ↔ Bidirectional | Cyrillic ↔ Latin | Zamanälif |
| Turkmen | ↔ Bidirectional | Cyrillic ↔ Latin | 1993 official Latin alphabet |
| Karakalpak | ↔ Bidirectional | Cyrillic ↔ Latin | 2016 Latin alphabet |
| Crimean Tatar | ↔ Bidirectional | Cyrillic ↔ Latin | Standard Crimean Tatar Latin |
| Uyghur | ↔ Bidirectional | Perso-Arabic ↔ Latin, Perso-Arabic ↔ Cyrillic, Latin ↔ Cyrillic | Uyghur Latin Yéziqi (ULY), Uyghur Cyrillic |
| Ottoman Turkish | → One-way | Latin → Perso-Arabic | Academic transcription |
| Old Turkic | → One-way | Runic → Latin | Turkological convention |
| All except Old Turkic (23) | → native script to CTS | Latin / Cyrillic / Perso-Arabic → CTS | [Common Turkic Alphabet](https://en.wikipedia.org/wiki/Common_Turkic_alphabet) |

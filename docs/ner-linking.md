# Named entities and links to Wikidata

[← Documentation](README.md)

`ner` finds the names in a text, `nel` (named entity linking) says who or what they are: both for **21 languages**, in all their
scripts. *Тоқаевтың*, *Tokayev* and *Toqayev* get the same Wikidata number, so you can count and compare people, places and
organisations across spellings and languages.

```python
import turkicnlp

nlp = turkicnlp.Pipeline("kaz", processors=["ner", "nel"])      # downloads both parts on first use (770 MB)
doc = nlp("Қасым-Жомарт Тоқаев Анкарада Ердоғанмен кездесті.")

for e in doc.entities:
    print(e.text, e.type, e.wikidata, e.name)
# Қасым-Жомарт Тоқаев PER Q200881 Kassym-Jomart Tokayev
# Анкарада LOC Q3640 Ankara
# Ердоғанмен PER Q39259 Recep Tayyip Erdoğan
```

Languages: Altai, Azerbaijani, Bashkir, Chuvash, Crimean Tatar, Gagauz, Iranian Azerbaijani, Karachay-Balkar, Karakalpak, Kazakh,
Khakas, Kumyk, Kyrgyz, Nogai, Sakha, Tatar, Turkish, Turkmen, Tuvan, Uyghur, Uzbek. All of them share one model and one knowledge base.

## What you get

| | |
|---|---|
| `entity.text`, `.start_char`, `.end_char` | the name as written, with its endings, and its place in your text |
| `entity.type` | `PER` people, `LOC` places, `ORG` institutions, parties, companies, media and teams, `EVENT`, `MISC` works, products, laws, awards |
| `entity.wikidata` | Wikidata number, or `None` if the name could not be linked |
| `entity.name`, `.description` | name (usually English) and short description of the linked entity |
| `entity.score` | probability of the link |
| `word.ner` | `B-PER`, `I-PER`, ..., `O` |

Titles and offices (*President*), peoples, languages, dates and general words such as *government* are no names.
`doc.to_dict(full=True)` has the entities with their links as plain data.

Count who is in the news, across languages:

```python
from collections import Counter

articles = {"kaz": ["Тоқаев Анкараға барды."], "tur": ["Erdoğan, Tokayev'i Ankara'da karşıladı."]}
count, names = Counter(), {}
for lang, texts in articles.items():
    nlp = turkicnlp.Pipeline(lang, processors=["ner", "nel"], use_gpu=True)
    for doc in nlp.batch(texts):
        found = {e.wikidata: e.name for e in doc.entities if e.wikidata}
        names.update(found)
        count.update(found.keys())
for number, n in count.most_common(10):
    print(n, number, names[number])
```

Look a name up without a text:

```python
from turkicnlp.entities import EntityLinker

EntityLinker().lookup("Самарқанддан", "uzb", limit=2)      # entities with this name, the best known first
```

## Settings

| Option of `Pipeline` | |
|---|---|
| `use_gpu=True` | NVIDIA GPU, or the one of a Mac |
| `ner_batch_size=16` | text parts that the model reads at the same time |
| `ner_backend="stanza"` | Turkish and Kazakh: the [Stanza](stanza.md) models, the default before 0.7.0; `"llm"`: a [language model](llm.md). `nel` works with all of them |
| `ner_model="folder"`, `nel_model="folder"` | files of your own instead of the released ones |

`turkicnlp.download("kaz", processors=["ner", "nel"])` downloads in advance, once for all 21 languages.

`Pipeline("tur")` and `Pipeline("kaz")` without `processors=` load `ner`, as before. For the other languages, and for `nel`, name
them: the model is large.

## How good is it?

F1 for people, places and organisations together, counted if the places overlap / if the borders are exact, too:

| Texts marked by people | `mmbert` (default) | `stanza` |
|---|---:|---:|
| Turkish, newspaper | **87.2** / **82.3** | 67.5 / 58.4 |
| Turkish, Wikipedia | **87.8** / **78.7** | 66.5 / 54.7 |
| Turkish, Starlang | 81.4 / 68.3 | **86.8** / **76.1** (trained on this data) |
| Kazakh, KazNERD | 86.6 / 76.6 | **96.6** / **94.2** (trained on this data) |
| Kyrgyz, KyrgyzNER | 88.6 / 60.8 | – |

Each data set has its own rules for what belongs to a name, which costs points with exact borders: KyrgyzNER counts titles. If you need the 25
types of KazNERD for Kazakh (dates, amounts, offices, ...), use `ner_backend="stanza"`.

On 2,656 news articles in all 21 languages F1 with exact borders is 88.2 (people 96, places 91, organisations 82, events 70, other 75);
by language from 81 (Uyghur in Arabic script; 87 in the Common Turkic Alphabet) to 93 (Iranian Azerbaijani). For `ner` and `nel` together,
92 % of the links are right and 83 % of the entities are found. **These articles were annotated by three large language models, not by people.**

Limits:

- Trained on news. Other kinds of text were not tested.
- The knowledge base is that of TurkicLex from December 2026: 3.3 million entities. Whoever became known later has no number, and most private
  persons have none.
- A city and the province of the same name can be confused, and a street can be taken for a village.

## Training data

The dataset is public: [turkicnlp/turkic-ner](https://huggingface.co/datasets/turkicnlp/turkic-ner). It has annotations, article links and a script that rebuilds the texts from the
Wayback Machine, because the texts belong to the news sites. [turkicnlp/turkic-news-topics](https://huggingface.co/datasets/turkicnlp/turkic-news-topics) has the topics of the same articles.

| | train | dev | test | all |
|---|---:|---:|---:|---:|
| articles | 7,945 | 810 | 2,654 | 11,409 |
| names | 84,888 | 8,461 | 29,390 | 122,739 |

400 training articles per language, fewer for Nogai (383), Altai (230) and Gagauz (132). Places 52,444, people 30,064, organisations 27,500, other 8,406, events 4,325; 60 % of the
names are linked, to 10,379 different entities. For the names, the scores above include two more test articles that have no links.

## How it works

`ner` is mmBERT-base, trained on 7,945 news articles whose names were marked by three large language models (two of three had to agree). It reads the
text itself, in parts that end with a sentence, so the result does not depend on the tokenizer. Uyghur in Latin, Cyrillic or the Common Turkic Alphabet is read as it
is; other scripts without models are [converted](architecture.md#processors-and-backends) first, which gave better results.

`nel` folds the letters of all scripts to one form, takes endings off step by step and looks the name up in the knowledge base. Gradient-boosted
trees then judge every candidate: how the name was found, how well known the entity is, whether type and country fit, whether the text mentions the places
of its description, and what the name meant in the annotated articles. If none is likely enough, there is no link.

Code of the training: [media-analytics/ner_linker](https://github.com/turkic-nlp/media-analytics). Licences: model Apache-2.0 (based on mmBERT, MIT),
knowledge base and linker CC BY-SA 4.0 (from [TurkicLex](https://github.com/turkic-nlp/turkic-lex)).

Dataset is available here: [https://huggingface.co/datasets/turkicnlp/turkic-ner](https://huggingface.co/datasets/turkicnlp/turkic-ner)
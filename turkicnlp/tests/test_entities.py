"""Tests for the mmBERT name model (``ner``) and entity linking (``nel``).

They use a small knowledge base and a linker with one tree, built here, and a stand-in for the
name model. The test at the end uses the released files (marked ``slow``).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import zipfile

import numpy as np
import pytest

from turkicnlp.entities import ENTITY_LANGUAGES, EntityLinker, files
from turkicnlp.entities.linker import _BITS, group_names, surroundings
from turkicnlp.entities.names import KEY_VERSION, key, key_hash, stems
from turkicnlp.models.document import Document, Sentence, Token, Word
from turkicnlp.pipeline import Pipeline, default_processors
from turkicnlp.processors import entity_linker, mmbert_ner
from turkicnlp.processors.base import ProcessorRequirementsError
from turkicnlp.processors.mmbert_ner import _decode, _windows, attach_entities, project
from turkicnlp.resources import downloader
from turkicnlp.resources.registry import ModelRegistry, ProcessorRegistry

ENTITIES = [        # number, name, type, description, (name, language) ...
    (1, "Kassym-Jomart Tokayev", "PER", "President of Kazakhstan since 2019",
     ("Қасым-Жомарт Тоқаев", "kaz"), ("Тоқаев", "kaz"), ("Tokayev", "eng"), ("Tokayev", "tur")),
    (2, "Ankara", "LOC", "capital of Turkey", ("Ankara", "tur"), ("Анкара", "kaz"), ("ئەنقەرە", "uig"),
     ("Ankara", "uig")),
    (3, "parliament", "ORG", "legislative body", ("Парламент", "kaz")),
    (4, "World War I", "EVENT", "1914-1918 global war", ("World War I", "eng")),
    (5, "World War II", "EVENT", "1939-1945 global war", ("World War II", "eng")),
    (6, "the same Ankara", "LOC", "an entry for the same city", ("Анкара қаласы", "kaz")),
    (7, "Rabiye Qadir", "PER", "Uyghur politician", ("Rabiye Qadir", "uig")),
]
FEATURES = 32


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A linker that takes a candidate if its name is known in the language of the text."""
    path = tmp_path_factory.mktemp("linker")
    con = sqlite3.connect(path / "kb.sqlite")
    con.executescript("""
        CREATE TABLE entity(qid INTEGER PRIMARY KEY, type TEXT, name TEXT, descr TEXT, langs INTEGER, names INTEGER, geo INTEGER);
        CREATE TABLE name(h INTEGER, qid INTEGER, langs INTEGER, PRIMARY KEY(h, qid)) WITHOUT ROWID;
    """)
    for qid, name, type_, descr, *names in ENTITIES:
        bits: dict[int, int] = {}
        for form, lang in names:
            h = key_hash(key(form, lang))
            bits[h] = bits.get(h, 0) | _BITS[lang]
        con.execute("INSERT INTO entity VALUES(?,?,?,?,?,?,NULL)",
                    (qid, type_, name, descr, sum({_BITS[x] for _, x in names}), len(names)))
        con.executemany("INSERT INTO name VALUES(?,?,?)", [(h, qid, b) for h, b in bits.items()])
    con.commit()
    con.close()
    # One tree: column 0 ("own") <= 0.5 -> 0.05, else 0.98. The leaves lead to themselves.
    np.savez(
        path / "linker.npz", feature=np.array([0, 0, 0], "u1"), threshold=np.array([.5, 0, 0]),
        left=np.array([1, 1, 2], "i4"), right=np.array([2, 1, 2], "i4"),
        value=np.array([0, -3.0, 4.0]), roots=np.array([0], "i4"),
        meant_names=np.frombuffer("kaz\tprezident\ntur\tbaskent".encode(), "u1"),
        meant=np.array([[0, 1, 5], [1, 2, 3]], "i8"), seen=np.array([[1, 5], [2, 3]], "i8"),
    )
    (path / "linker.json").write_text(json.dumps({
        "version": "test", "key_version": KEY_VERSION, "features": ["x"] * FEATURES, "baseline": 0.0,
        "depth": 1, "threshold": 0.4, "strict": {"PER": 0.6}, "same": {"6": 2},
        "languages": list(ENTITY_LANGUAGES),
    }), encoding="utf-8")
    return path


@pytest.fixture
def linker(folder):
    return EntityLinker(folder)


class FakeNames:
    """Finds the given names wherever they stand, instead of the model."""

    def __init__(self, **names):
        self.names, self.read = names, []

    def find(self, texts, batch_size=16):
        self.read += texts
        out = []
        for t in texts:
            hits = [(t.find(n), n, y) for y, ns in self.names.items() for n in ns]
            out.append(sorted((i, i + len(n), y) for i, n, y in hits if i >= 0))
        return out


@pytest.fixture
def fake(monkeypatch):
    def use(**names):
        model = FakeNames(**names)
        monkeypatch.setattr(mmbert_ner._NameModels, "get", classmethod(lambda cls, f, g: model))
        return model

    return use


def pipeline(lang, folder=None, processors=("ner", "nel"), **kw):
    kw.setdefault("tokenize_backend", "rule_arabic" if lang in ("uig", "azb") else "rule")
    return Pipeline(lang, processors=list(processors), nel_model=str(folder) if folder else None, **kw)


# --- keys of names ------------------------------------------------------------------------------

class TestKeys:
    def test_same_key_in_all_scripts(self):
        assert key("Тоқаев", "kaz") == key("Tokayev") == key("Toqayev") == key("توقايەۋ", "uig") == "tokaev"
        assert key("Oʻzbekiston", "uzb") == key("Ўзбекистон", "uzb") == key("Özbekiston", "uzb")
        assert key("Ýaşyl", "tuk") == key("Yaşıl", "tur")

    def test_roman_numbers_stay_apart(self):
        assert key("World War I") != key("World War II") == "vorld var ii"
        assert key("Anna") == key("Ana")

    def test_stems_take_endings_off_step_by_step(self):
        found = stems(key("Тоқаевтың", "kaz"))
        assert found[0] == ("tokaevtin", 0) and ("tokaev", 3) in found
        assert ("ankara", 2) in stems(key("Анкараға", "kaz"))
        assert stems("van") == [("van", 0)]                     # never shorter than three letters
        assert ("kasim jomart tokaev", 3) in stems(key("Қасым-Жомарт Тоқаевтан", "kaz"))

    def test_the_hash_never_changes(self):
        """The knowledge base stores these numbers: another result needs a new one (KEY_VERSION)."""
        assert KEY_VERSION == 1
        assert key_hash("ankara") == 4362923013181845869
        assert key_hash(key("Қасым-Жомарт Тоқаев", "kaz")) == 4167120866776381940


# --- linker -------------------------------------------------------------------------------------

class TestLinker:
    def test_lookup(self, linker):
        first = linker.lookup("Тоқаевтың", "kaz")[0]
        assert (first.wikidata, first.name, first.type) == ("Q1", "Kassym-Jomart Tokayev", "PER")
        assert first.score is None and first.url == "https://www.wikidata.org/wiki/Q1"
        assert linker.lookup("Ankara'ya", "tur")[0].wikidata == "Q2"
        assert linker.lookup("Парламент", "kaz") == []          # a general word, not a name
        assert linker.lookup("Xyzabc", "kaz") == [] == linker.lookup("", "kaz")

    def test_link(self, linker):
        text = "Тоқаев Анкараға барды. Белгісіз Адам да барды."
        got = linker.link(text, "kaz", [(0, 6, "PER"), (7, 15, "LOC"), (23, 36, "PER")])
        assert {k: v.wikidata for k, v in got.items()} == {(0, 6): "Q1", (7, 15): "Q2"}
        assert got[0, 6].score == pytest.approx(1 / (1 + np.exp(-4)), abs=1e-4)

    def test_unlikely_candidates_are_no_link(self, linker):
        assert linker.link("World War II", "kaz", [(0, 12, "EVENT")]) == {}     # known in English only

    def test_entries_that_count_as_one(self, linker):
        got = linker.link("Анкара қаласы", "kaz", [(0, 13, "LOC")])
        assert got[0, 13].wikidata == "Q2"

    def test_meaning_learned_from_articles(self, linker):
        """The knowledge base does not know this form; the annotated articles do."""
        assert linker.link("Президент", "kaz", [(0, 9, "PER")])[0, 9].wikidata == "Q1"
        assert linker.link("Президент", "tur", [(0, 9, "PER")]) == {}

    def test_surname_belongs_to_the_full_name(self):
        text = "Қасым-Жомарт Тоқаев келді. Тоқаевтың сөзі. Тоқаев кетті. Анкара."
        spans = [(0, 19, "PER"), (27, 36, "PER"), (43, 49, "PER"), (57, 63, "LOC")]
        groups = group_names(text, "kaz", spans)
        assert [(g.type, g.forms[0], g.spans) for g in groups] == [
            ("PER", "Қасым-Жомарт Тоқаев", spans_of(spans, "PER")), ("LOC", "Анкара", [(57, 63)])]

    def test_two_people_with_one_surname_stay_apart(self):
        text = "Ali Aslan ve Can Aslan. Aslan geldi."
        groups = group_names(text, "tur", [(0, 9, "PER"), (13, 22, "PER"), (24, 29, "PER")])
        assert len(groups) == 3

    def test_surroundings_are_the_capitalised_words(self):
        assert surroundings("Bursa ve kitap", "tur") == {"bursa", "burs"} | surroundings("Bursa", "tur")
        assert "kitap" not in surroundings("Bursa ve kitap", "tur")

    def test_trees_are_walked_to_their_leaves(self, linker):
        x = np.zeros((3, FEATURES), np.float32)
        x[1, 0], x[2, 0] = .5, 2
        low, high = 1 / (1 + np.exp(3)), 1 / (1 + np.exp(-4))
        assert linker._probabilities(x) == pytest.approx([low, low, high])

    def test_files_of_another_version_are_rejected(self, folder, tmp_path):
        for name in ("kb.sqlite", "linker.npz"):
            (tmp_path / name).write_bytes((folder / name).read_bytes())
        info = json.loads((folder / "linker.json").read_text(encoding="utf-8"))
        (tmp_path / "linker.json").write_text(json.dumps({**info, "key_version": 99}), encoding="utf-8")
        with pytest.raises(ValueError, match="another version"):
            EntityLinker(tmp_path)


def spans_of(spans, type_):
    return [(s, e) for s, e, t in spans if t == type_]


# --- name model: text parts, labels, places -----------------------------------------------------

class Encoding:
    """Two letters per piece, one special piece at each end."""

    def __init__(self, text):
        self.offsets, self.ids, self.special_tokens_mask = [(0, 0)], [1], [1]
        for m in mmbert_ner._WORD.finditer(text):
            for i in range(m.start(), m.end(), 2):
                self.offsets.append((i, min(i + 2, m.end())))
                self.ids.append(len(self.ids) + 1)
                self.special_tokens_mask.append(0)
        self.offsets.append((0, 0))
        self.ids.append(2)
        self.special_tokens_mask.append(1)


class TestWindows:
    def parts(self, text, size):
        words = [m.span() for m in mmbert_ner._WORD.finditer(text)]
        return words, _windows(Encoding(text), text, words, size)

    def test_short_texts_are_one_part(self):
        words, parts = self.parts("Мен мектепке бардым", 50)
        assert len(parts) == 1 and [k for _, k in parts[0][1]] == [0, 1, 2]

    @pytest.mark.parametrize("size", [8, 12, 20, 33])
    def test_no_word_is_lost_and_no_part_too_long(self, size):
        text = "Qasym Toqaev keldi. Bizdiñ elge Ankara qalasynan qonaqtar keldi, olar Almaty men " * 4
        words, parts = self.parts(text, size)
        assert len(parts) > 1 and all(len(ids) <= size for ids, _ in parts)
        assert [k for _, first in parts for _, k in first] == list(range(len(words)))
        assert all(ids[0] == 1 and ids[-1] == 2 for ids, _ in parts)

    def test_parts_end_with_a_sentence(self):
        text = "bir iki üç dört. beş altı yedi sekiz dokuz on"
        words, parts = self.parts(text, 14)
        assert parts[1][1][0][1] == 4                           # "beş"


def test_decode():
    words = [(0, 3), (4, 7), (8, 11), (12, 15)]
    assert _decode(words, ["B-PER", "I-PER", "O", "B-LOC"]) == [(0, 7, "PER"), (12, 15, "LOC")]
    assert _decode(words, ["I-PER", "B-PER", "I-LOC", "O"]) == [(0, 3, "PER"), (4, 7, "PER"), (8, 11, "LOC")]


def doc_of(text, *sentences):
    """Document with the given tokens per sentence."""
    doc, at = Document(text=text, lang="kaz"), 0
    for tokens in sentences:
        sent = Sentence(text=" ".join(tokens))
        for i, t in enumerate(tokens, 1):
            at = text.index(t, at)
            w = Word(id=i, text=t, start_char=at, end_char=at + len(t))
            at += len(t)
            sent.words.append(w)
            sent.tokens.append(Token(id=(i,), text=t, words=[w], start_char=w.start_char, end_char=w.end_char))
        doc.sentences.append(sent)
    return doc


class TestPlaces:
    def test_bio_tags_and_words(self):
        doc = doc_of("Тоқаев Айбек Анкарада.", ["Тоқаев", "Айбек", "Анкарада", "."])
        attach_entities(doc, [(13, 21, "LOC"), (0, 12, "PER")])
        assert [w.ner for w in doc.words] == ["B-PER", "I-PER", "B-LOC", "O"]
        assert [(e.text, e.type, len(e.words)) for e in doc.entities] == [
            ("Тоқаев Айбек", "PER", 2), ("Анкарада", "LOC", 1)]

    def test_name_across_a_wrong_sentence_end_stays_whole(self):
        doc = doc_of("Келген А. Жұманов еді", ["Келген", "А."], ["Жұманов", "еді"])
        attach_entities(doc, [(7, 17, "PER")])
        assert [e.text for e in doc.sentences[0].entities] == ["А. Жұманов"]
        assert doc.sentences[1].entities == []
        assert [w.ner for w in doc.words] == ["O", "B-PER", "I-PER", "O"]

    def test_two_names_in_one_token(self):
        doc = doc_of("Ankara-Bursa yolu", ["Ankara-Bursa", "yolu"])
        attach_entities(doc, [(0, 6, "LOC"), (7, 12, "LOC")])
        assert [(e.text, e.start_char) for e in doc.entities] == [("Ankara", 0), ("Bursa", 7)]
        assert [w.ner for w in doc.words] == ["B-LOC", "O"]

    def test_running_again_replaces_the_names(self):
        doc = doc_of("Ankara yolu", ["Ankara", "yolu"])
        attach_entities(doc, [(0, 6, "LOC")])
        attach_entities(doc, [])
        assert doc.entities == [] and [w.ner for w in doc.words] == ["O", "O"]

    def test_project(self):
        assert project("Şincañ  rayoni.", "شىنجاڭ  رايونى.", [(0, 6, "LOC"), (8, 14, "LOC")]) == [(0, 6), (8, 14)]
        assert project("bir iki", "biriki", []) is None


# --- pipeline -----------------------------------------------------------------------------------

class TestPipeline:
    def test_names_with_wikidata_numbers(self, fake, folder):
        fake(PER=["Тоқаев"], LOC=["Анкараға"], ORG=["Самұрық"])
        doc = pipeline("kaz", folder)("Бүгін Тоқаев Анкараға барды. Самұрық та.")
        assert [(e.text, e.type, e.wikidata, e.name) for e in doc.entities] == [
            ("Тоқаев", "PER", "Q1", "Kassym-Jomart Tokayev"), ("Анкараға", "LOC", "Q2", "Ankara"),
            ("Самұрық", "ORG", None, None)]
        assert doc.entities[1].description == "capital of Turkey" and 0.9 < doc.entities[1].score <= 1
        assert doc._processor_log[-2:] == ["ner:mmbert", "nel:wikidata"]

    def test_nel_loads_ner(self, fake, folder):
        fake()
        assert pipeline("kaz", folder, ["nel"]).processors == ["tokenize", "ner", "nel"]

    def test_json_output(self, fake, folder):
        fake(PER=["Тоқаев"], ORG=["Самұрық"])
        ents = [e for s in pipeline("kaz", folder)("Тоқаев Самұрық").to_dict(full=True)["sentences"]
                for e in s["entities"]]
        assert ents[0]["wikidata"] == "Q1" and "wikidata" not in ents[1]
        json.dumps(ents)

    def test_transliterated_input(self, fake, folder):
        """Kazakh in Latin letters is converted for the model; the results refer to the input."""
        model = fake(PER=["Тоқаев"])
        text = "Bügin Toqaev keldi."
        doc = pipeline("kaz", folder)(text)
        assert "Тоқаев" in model.read[0] and doc.text == text
        (e,) = doc.entities
        assert (e.text, e.wikidata) == ("Toqaev", "Q1") and text[e.start_char:e.end_char] == "Toqaev"

    def test_uyghur_input_is_read_as_it_is(self, fake, folder):
        model = fake(PER=["Rabiye Qadir"], LOC=["Ankarada"])
        text = "Bügün «Rabiye Qadir» Ankarada söz qildi."
        doc = pipeline("uig", folder)(text)
        assert model.read == [text] and doc.text == text and doc.script == "Latn"
        assert [(e.text, e.wikidata) for e in doc.entities] == [("Rabiye Qadir", "Q7"), ("Ankarada", "Q2")]
        for e in doc.entities:
            assert text[e.start_char:e.end_char] == e.text
        assert [(w.text, w.ner) for w in doc.words if w.ner != "O"] == [
            ("Rabiye", "B-PER"), ("Qadir", "I-PER"), ("Ankarada", "B-LOC")]

    def test_batch_gives_the_same(self, fake, folder):
        fake(PER=["Тоқаев"], LOC=["Анкара"])
        texts = ["Тоқаев келді.", "", "Анкара қаласы.", "Ештеңе жоқ."]
        nlp = pipeline("kaz", folder, script="Cyrl")
        assert [[e.wikidata for e in d.entities] for d in nlp.batch(texts)] == [["Q1"], [], ["Q2"], []]
        assert [[e.wikidata for e in nlp(t).entities] for t in texts] == [["Q1"], [], ["Q2"], []]

    def test_types_of_other_ner_backends(self, folder):
        proc = entity_linker.EntityLinkingProcessor("kaz", config={"model": str(folder)})
        proc.load()
        doc = doc_of("Тоқаев Анкара Анкара", ["Тоқаев", "Анкара", "Анкара"])
        attach_entities(doc, [(0, 6, "PERSON"), (7, 13, "GPE"), (14, 20, "MONEY")])
        assert [e.wikidata for e in proc.process(doc).entities] == ["Q1", "Q2", None]

    def test_needs_tokens(self, fake):
        fake()
        proc = mmbert_ner.MmBertNERProcessor("kaz")
        proc.load()
        with pytest.raises(ProcessorRequirementsError):
            proc.process(Document(text="Тоқаев", lang="kaz"))

    def test_licences(self, fake, folder):
        fake()
        parts = pipeline("kaz", folder).license_info["components"]
        assert parts["nel"]["license"] == "CC-BY-SA-4.0" and "mmBERT" in parts["ner"]["note"]


# --- catalog and downloads ----------------------------------------------------------------------

class TestCatalog:
    def test_languages(self):
        catalog = ModelRegistry.load_catalog()
        for lang, info in catalog.items():
            for procs in info["processors"].values():
                has = {"ner": procs.get("ner", {}).get("default") == "mmbert",
                       "nel": procs.get("nel", {}).get("default") == "wikidata"}
                assert set(has.values()) == {lang in ENTITY_LANGUAGES}, (lang, has)
        assert len(ENTITY_LANGUAGES) == 21

    def test_registered(self):
        assert ProcessorRegistry.get("ner", "mmbert") is mmbert_ner.MmBertNERProcessor
        assert ProcessorRegistry.get("nel", "wikidata") is entity_linker.EntityLinkingProcessor

    @pytest.mark.parametrize("lang", ENTITY_LANGUAGES)
    def test_default_pipeline(self, lang):
        """The model is large: where there was no NER before, it is loaded only on request."""
        procs = next(iter(ModelRegistry.load_catalog()[lang]["processors"].values()))
        names = default_processors(procs)
        assert ("ner" in names) == (lang in ("tur", "kaz")) and "nel" not in names

    @pytest.mark.parametrize("lang", ["tur", "kaz"])
    def test_stanza_is_still_there(self, lang):
        plan = dict(Pipeline(lang, processors=None, ner_backend="stanza")._plan())
        assert plan["ner"] == "stanza"
        assert dict(Pipeline(lang)._plan())["ner"] == "mmbert"

    @pytest.mark.parametrize("lang", ["ota", "otk", "klj"])
    def test_other_languages_say_so(self, lang):
        with pytest.raises(ValueError, match="No backend available for processor 'nel'"):
            Pipeline(lang, processors=["nel"])


@pytest.fixture
def release(tmp_path, monkeypatch):
    """Small zip files in place of the release."""
    place = tmp_path / "release"
    place.mkdir()
    monkeypatch.setattr(files, "RELEASE", place.as_uri() + "/")
    for kind, archive in list(files.ARCHIVES.items()):
        path = place / f"{archive.name}.zip"
        with zipfile.ZipFile(path, "w") as zf:
            for name in (*archive.files, "README.md", "sub/other.txt", "../outside.txt"):
                zf.writestr(name, f"{kind} {name}")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        changed = files.Archive(**{**archive.__dict__, "sha256": sha})
        monkeypatch.setitem(files.ARCHIVES, kind, changed)
    return place


class TestDownload:
    def test_one_download_for_all_languages(self, release, tmp_path, capsys):
        for lang in ("kir", "tat", "uig"):
            downloader.download(lang, processors=["ner", "nel"], model_dir=str(tmp_path / "models"))
        assert capsys.readouterr().out.count("Downloading the") == 2
        shared = tmp_path / "models" / "multilingual"
        assert sorted(p.name for p in shared.iterdir()) == sorted(a.name for a in files.ARCHIVES.values())
        assert sorted(p.name for p in (shared / files.ARCHIVES["nel"].name).iterdir()) == [
            "README.md", "kb.sqlite", "linker.json", "linker.npz"]
        assert not list(tmp_path.rglob("outside.txt")) and not list(shared.glob("*.zip"))

    def test_force(self, release, tmp_path):
        with ModelRegistry.using_dir(tmp_path):
            path = files.ensure_archive("nel")
            (path / "linker.json").write_text("old")
            assert files.ensure_archive("nel") == path
            assert (path / "linker.json").read_text() == "old"
            files.ensure_archive("nel", force=True)
            assert (path / "linker.json").read_text() == "nel linker.json"

    def test_damaged_file(self, release, tmp_path):
        name = files.ARCHIVES["nel"].name
        (release / f"{name}.zip").write_bytes(b"damaged")
        with ModelRegistry.using_dir(tmp_path / "models"):
            with pytest.raises(ValueError, match="SHA-256 mismatch"):
                files.ensure_archive("nel")
        assert not list((tmp_path / "models" / "multilingual").iterdir())

    def test_own_folder(self, folder, tmp_path):
        assert files.ensure_archive("nel", str(folder)) == folder
        with pytest.raises(FileNotFoundError, match="model.safetensors"):
            files.ensure_archive("ner", str(tmp_path))

    def test_checksums_are_filled_in(self):
        for archive in files.ARCHIVES.values():
            assert len(archive.sha256) == 64 and int(archive.sha256, 16)
            assert archive.url.endswith(f"/{archive.name}.zip")


# --- the model class, with a tiny network -------------------------------------------------------

def test_model_class_with_a_tiny_network(tmp_path):
    """A network of one layer that calls every capital "А" the beginning of a place."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {"<pad>": 0, "<unk>": 1, "Анкара": 2, "қаласы": 3, "келді": 4}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.enable_truncation(4)                                # must be switched off by the class
    tok.save(str(tmp_path / "tokenizer.json"))
    labels = ["O", "B-LOC", "I-LOC"]
    config = transformers.BertConfig(
        vocab_size=5, hidden_size=8, num_hidden_layers=1, num_attention_heads=1, intermediate_size=8,
        max_position_embeddings=512, pad_token_id=0, num_labels=3, id2label=dict(enumerate(labels)),
        label2id={x: i for i, x in enumerate(labels)},
    )
    torch.manual_seed(0)
    model = transformers.BertForTokenClassification(config)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        emb = model.bert.embeddings
        emb.LayerNorm.weight.fill_(1)
        for layer in model.bert.encoder.layer:
            layer.attention.output.LayerNorm.weight.fill_(1)
            layer.output.LayerNorm.weight.fill_(1)
        for i in range(5):
            emb.word_embeddings.weight[i, i] = 4
        model.classifier.weight[1, 2] = model.classifier.weight[2, 3] = 1
        model.classifier.bias[0] = .5
    model.save_pretrained(tmp_path)
    names = mmbert_ner.NameModel(tmp_path, torch.device("cpu"))
    long = "келді " * 300 + "Анкара қаласы"                 # two parts
    assert names.find(["Анкара қаласы келді", "", "келді", long, "!"]) == [
        [(0, 13, "LOC")], [], [], [(1800, 1813, "LOC")], []]


@pytest.mark.slow
def test_released_files():
    """Downloads 770 MB on the first run."""
    nlp = Pipeline("kaz", processors=["ner", "nel"], tokenize_backend="rule")
    doc = nlp("Қасым-Жомарт Тоқаев Анкарада Ердоғанмен кездесті.")
    assert [(e.type, e.wikidata) for e in doc.entities] == [
        ("PER", "Q200881"), ("LOC", "Q3640"), ("PER", "Q39259")]
    doc = Pipeline("uig", processors=["ner", "nel"], tokenize_backend="rule_arabic")("ئۈرۈمچى شەھىرى")
    assert [e.wikidata for e in doc.entities] == ["Q16959"]

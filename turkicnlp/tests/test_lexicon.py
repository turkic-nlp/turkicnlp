"""Tests for the TurkicLex lexicon and the processors that use it.

They run on a small made-up lexicon file (Kazakh, two licence layers); nothing is downloaded.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import zipfile

import pytest

import turkicnlp
from turkicnlp import Lexicon, Pipeline
from turkicnlp.lexicon import LexiconNotInstalled, find_lexicon, fold_key, lexicon_installed
from turkicnlp.lexicon.keys import KEY_VERSION, ud_features
from turkicnlp.models.document import Document, Sentence, Word
from turkicnlp.processors.lemmatizer import DictionaryLemmatizer
from turkicnlp.processors.lexicon import citation_forms, refine_lemma, verb_stem

SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT) WITHOUT ROWID;
CREATE TABLE entry(id INTEGER PRIMARY KEY, key TEXT, lemma TEXT, cts TEXT, upos TEXT, nsrc INT, freq INT, spellings TEXT, form_of INT);
CREATE TABLE tagset(id INTEGER PRIMARY KEY, tags TEXT, feats TEXT);
CREATE TABLE form(key TEXT, entry INT, tags INT, form TEXT, PRIMARY KEY(key, entry)) WITHOUT ROWID;
CREATE TABLE corpus(key TEXT, entry INT, PRIMARY KEY(key, entry)) WITHOUT ROWID;
CREATE TABLE tr(entry INT, lang TEXT, word TEXT, status INT, conf REAL, nsrc INT, PRIMARY KEY(entry, lang, word)) WITHOUT ROWID;
CREATE TABLE concept(id INTEGER PRIMARY KEY, ili TEXT, wikidata TEXT, definition TEXT);
CREATE TABLE sense(entry INT, concept INT, gloss TEXT, examples TEXT, status INT);
CREATE TABLE cognate(entry INT, set_id INT, PRIMARY KEY(entry, set_id)) WITHOUT ROWID;
CREATE TABLE cognate_member(set_id INT, lang TEXT, form TEXT, PRIMARY KEY(set_id, lang, form)) WITHOUT ROWID;
"""
#      id lemma   upos   sources freq spellings        form_of
OPEN = [(1, "кітап", "NOUN", 20, 9000, "кітап\tkitap", None), (2, "бару", "VERB", 14, 8000, None, None),
        (3, "оқу", "VERB", 9, 5000, None, None), (4, "алма", "NOUN", 10, 700, None, None),
        (5, "алу", "VERB", 12, 9900, None, None), (6, "Алматы", "PROPN", 5, 3000, None, None),
        (7, "баратын", "ADJ", 1, 50, None, 2), (8, "оқы", "VERB", 3, 4000, None, None),
        (9, "-да", "X", 1, 0, None, None)]
FORMS = [("кітаптар", 1, "plural", "Number=Plur"), ("барды", 2, "past", "Tense=Past"),
         ("алма", 5, "negative|imperative", "Mood=Imp|Polarity=Neg")]


def make_file(path, layer, entries, forms=(), lang="kaz", key_version=KEY_VERSION):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO meta VALUES (?, ?)", [
        ("lang", lang), ("version", "test"), ("key_version", str(key_version)), ("entries", str(len(entries)))])
    db.execute("INSERT INTO tagset VALUES (1, '', '_')")
    for i, lemma, upos, n, freq, spellings, form_of in entries:
        key = fold_key(lemma, lang)
        db.execute("INSERT INTO entry VALUES (?,?,?,NULL,?,?,?,?,?)", (i, key, lemma, upos, n, freq, spellings, form_of))
        for s in (spellings or lemma).split("\t"):
            db.execute("INSERT INTO form VALUES (?, ?, 1, NULL)", (fold_key(s, lang), i))
    for n, (form, entry, tags, feats) in enumerate(forms, 2):
        db.execute("INSERT INTO tagset VALUES (?, ?, ?)", (n, tags, feats))
        db.execute("INSERT INTO form VALUES (?, ?, ?, NULL)", (fold_key(form, lang), entry, n))
    return db


@pytest.fixture
def models(tmp_path, monkeypatch):
    base = tmp_path / "kaz" / "lexicon"
    db = make_file(base / "kaz.lexicon.open.sqlite", "open", OPEN, FORMS)
    db.execute("INSERT INTO corpus VALUES ('кітапсыз', 1)")
    db.executemany("INSERT INTO tr VALUES (1, ?, ?, ?, ?, ?)", [
        ("en", "book", 0, 0.76, 7), ("tur", "kitap", 0, 0.9, 12), ("tyv", "ном", 1, 0.5, 1)])
    db.execute("INSERT INTO concept VALUES (1, 'i70180', 'Q571', 'a written work')")
    db.execute("INSERT INTO sense VALUES (1, 1, NULL, 'жақсы кітап', 0)")
    db.execute("INSERT INTO cognate VALUES (1, 1)")
    db.executemany("INSERT INTO cognate_member VALUES (1, ?, ?)", [("uzb", "kitob"), ("kaz", "кітап")])
    db.commit()
    db.close()
    db = make_file(base / "kaz.lexicon.nc.sqlite", "nc", [(20, "қалам", "NOUN", 2, 100, None, None)])
    db.execute("INSERT INTO tr VALUES (1, 'en', 'volume', 0, 0.5, 1)")
    db.commit()
    db.close()
    monkeypatch.setenv("TURKICNLP_MODELS_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def lex(models):
    return Lexicon("kaz", layers="open")


class TestKeys:
    def test_case_and_dotted_i(self):
        assert fold_key("Iğdır", "tur") == "ığdır"
        assert fold_key("İstanbul", "tur") == "istanbul"
        assert fold_key("IT", "tuk") == "it"

    def test_uzbek_alphabets_share_a_key(self):
        assert fold_key("Oʻzbekcha", "uzb") == fold_key("O'zbekcha", "uzb") == fold_key("Özbekça", "uzb")
        assert fold_key("shahar", "uzb") == fold_key("şahar", "uzb")

    def test_affix_is_not_the_word(self):
        assert fold_key("-да", "kaz") == "-да"
        assert fold_key("ата-ана", "kaz") == fold_key("ата ана", "kaz")

    def test_ud_features(self):
        assert ud_features(["N;ABL;SG;PSS1S"], "NOUN") == "Case=Abl|Number=Sing|Number[psor]=Sing|Person[psor]=1"
        assert ud_features([], "NOUN") == "_"


class TestLexicon:
    def test_lookup_lemma_form_and_script(self, lex):
        assert [e.lemma for e in lex.lookup("Кітап")] == ["кітап"]
        entry = lex.lookup("кітаптар")[0]
        assert (entry.lemma, entry.analysis.kind, entry.analysis.feats) == ("кітап", "form", "Number=Plur")
        assert lex.lookup("kitap")[0].lemma == "кітап"
        assert lex.lookup("жоқсөз") == []

    def test_entry_details(self, lex):
        e = lex.lookup("кітап")[0]
        assert [(t.lang, t.word, t.status) for t in e.translations()] == [
            ("en", "book", "attested"), ("tur", "kitap", "attested"), ("tyv", "ном", "inferred")]
        assert e.translations("eng")[0].word == "book"
        assert e.translations("tyv", inferred=False) == []
        assert e.senses[0].concept == "i70180" and e.senses[0].examples == ("жақсы кітап",)
        assert [(c.lang, c.form) for c in e.cognates] == [("uzb", "kitob")]
        assert "Number=Plur" in {f.feats for f in e.forms}
        assert e.license == "CC-BY-SA-4.0"
        json.dumps(e.to_dict(), ensure_ascii=False)

    def test_pos_ranks_readings(self, lex):
        assert lex.analyze("алма")[0].lemma == "алма"
        assert lex.analyze("алма", "VERB")[0].lemma == "алу"

    def test_unlisted_forms_by_rule(self, lex):
        noun = lex.analyze("кітаптарымызда")[0]
        assert (noun.lemma, noun.kind) == ("кітап", "rule")
        assert noun.feats == "Case=Loc|Number=Plur|Number[psor]=Plur|Person[psor]=1"
        verb = lex.analyze("бармадым")[0]
        assert (verb.lemma, verb.feats) == ("бару", "Polarity=Neg|Tense=Past")
        assert not lex.is_word("кітаптарымызда") and not lex.is_word("кітапсыз")
        assert lex.is_word("кітаптар") and "барды" in lex

    def test_affix_entries_do_not_match_words(self, lex):
        assert lex.lookup("да") == [] and lex.lookup("-да")[0].lemma == "-да"

    def test_layers(self, models, lex):
        both = Lexicon("kaz")
        assert both.layers == ["open", "nc"] and lexicon_installed("kaz") == ["open", "nc"]
        assert both.lookup("қалам")[0].license == "CC-BY-NC-SA-4.0" and not lex.lookup("қалам")
        # an add-on layer can add facts to an open entry
        assert {t.word for t in both.translate("кітап", "eng")} == {"book", "volume"}
        assert len(both) == len(OPEN) + 1

    def test_search_and_frequency(self, lex):
        assert [e.lemma for e in lex.search("кіт")] == ["кітап"]
        assert lex.frequency("кітаптар") == 9000 and lex.frequency("жоқсөз") == 0

    def test_missing_and_outdated_files(self, models, tmp_path):
        with pytest.raises(LexiconNotInstalled):
            Lexicon("kir", download=False)
        with pytest.raises(ValueError, match="Unknown layer"):
            Lexicon("kaz", layers=["free"])
        make_file(tmp_path / "old" / "kaz.lexicon.open.sqlite", "open", OPEN, key_version=0).commit()
        with pytest.raises(RuntimeError, match="another version"):
            Lexicon("kaz", path=tmp_path / "old")

    def test_threads(self, lex):
        out = []
        threads = [threading.Thread(target=lambda: out.append(lex.lookup("кітаптар")[0].lemma)) for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert out == ["кітап"] * 4


class TestLemmas:
    def test_verb_stems(self, lex):
        assert verb_stem("gitmek", "tur") == "git"
        assert verb_stem("бару", "kaz") == "бар"
        assert verb_stem("оқу", "kaz", lex) == "оқы"
        assert "оқу" in citation_forms("оқы", "kaz")

    def test_pipeline(self, models):
        nlp = Pipeline("kaz", processors=["lemma"], lemma_backend="dictionary", tokenize_backend="rule")
        doc = nlp("Айша кітаптарымызды оқыды, бармады.")
        assert [w.lemma for w in doc.words] == ["айша", "кітап", "оқы", ",", "бар", "."]

    def test_dictionary_form(self, models):
        nlp = Pipeline("kaz", processors=["lemma"], lemma_backend="dictionary", tokenize_backend="rule",
                       lemma_verb_form="dictionary")
        assert [w.lemma for w in nlp("ол барды").words][-1] == "бару"

    def test_unknown_words_keep_an_earlier_lemma(self, lex):
        w = Word(id=1, text="Парижде", upos="PROPN")
        w._provenance["morph"] = {"lemma": "Париж"}
        doc = Document(text="Парижде", lang="kaz", sentences=[Sentence(text="Парижде", tokens=[], words=[w])])
        doc._processor_log.append("tokenize:rule")
        proc = DictionaryLemmatizer("kaz", config={"lexicon": lex})
        proc.load()
        proc.process(doc)
        assert w.lemma == "Париж"

    def test_refine_only_replaces_non_words(self, lex):
        assert refine_lemma(lex, "кітаптар", "кітапт", "NOUN") == "кітап"
        assert refine_lemma(lex, "кітаптар", "кітап", "NOUN") == "кітап"
        assert refine_lemma(lex, "барды", "бары", "VERB") == "бар"
        assert refine_lemma(lex, "жоқсөзді", "жоқсө", "NOUN") == "жоқсө"
        assert refine_lemma(None, "кітаптар", "кітапт", "NOUN") == "кітапт"


class TestProcessors:
    def test_lexicon_processor(self, models):
        nlp = Pipeline("kaz", processors=["lexicon"], tokenize_backend="rule")
        words = nlp("Кітаптар жоқсөз.").words
        assert words[0].entries[0].lemma == "кітап" and words[1].entries == [] and words[2].entries == []
        assert "lexicon" in nlp.license_info["components"]

    def test_apertium_fallback_uses_lexicon(self, lex):
        from turkicnlp.processors.morphology import ApertiumMorphProcessor

        proc = ApertiumMorphProcessor("kaz")
        assert proc._fallback_for_unknown("кітаптар") is None
        proc._lex = lex
        got = proc._fallback_for_unknown("кітаптар")
        assert (got["lemma"], got["upos"], got["feats"]) == ("кітап", "NOUN", "Number=Plur")

    def test_apertium_ranking_uses_lexicon(self, lex):
        from turkicnlp.processors.morphology import ApertiumMorphProcessor

        proc = ApertiumMorphProcessor("kaz")
        proc._lex = lex
        assert ("бар", "VERB") in proc._attested_readings("барды")

    def test_morpheme_tokenizer_with_the_lexicon_alone(self, lex):
        from turkicnlp.processors.morpheme_tokenizer import MorphemeTokenizer

        tok = MorphemeTokenizer("kaz", lexicon=lex)
        tok._lex, tok._loaded = lex, True
        assert tok.segment("кітаптарымызда").segments == ["кітап", "тар", "ымыз", "да"]

    def test_switches(self, models, monkeypatch):
        assert find_lexicon("kaz") is None                       # TURKICNLP_LEXICON=off, see conftest
        monkeypatch.delenv("TURKICNLP_LEXICON")
        assert find_lexicon("kaz") is find_lexicon("kaz")        # one shared copy
        assert find_lexicon("kaz", False) is None
        assert find_lexicon("kaz", ["open"]).layers == ["open"]
        assert find_lexicon("kir") is None                       # not installed, no download


class TestDownload:
    @pytest.fixture
    def catalog(self, tmp_path, monkeypatch):
        src = tmp_path / "src"
        make_file(src / "kaz.lexicon.open.sqlite", "open", OPEN, FORMS).commit()
        archive = src / "kaz.lexicon.open.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.write(src / "kaz.lexicon.open.sqlite", "kaz.lexicon.open.sqlite")
            z.writestr("LICENSE.open.txt", "licence")
        part = {"url": archive.as_uri(), "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "license": "CC-BY-SA-4.0", "entries": len(OPEN), "size_mb": 0.1}
        cat = {"kaz": {"scripts": {"primary": "Cyrl", "available": ["Cyrl"]}, "processors": {},
                       "lexicon": {"type": "turkiclex", "version": "test", "layers": {"open": part}}}}
        monkeypatch.setattr("turkicnlp.resources.registry.ModelRegistry.load_catalog", classmethod(lambda cls: cat))
        monkeypatch.setenv("TURKICNLP_MODELS_DIR", str(tmp_path / "models"))
        return part

    def test_download_and_use(self, catalog, tmp_path):
        turkicnlp.download("kaz", processors=["lexicon"])
        base = tmp_path / "models" / "kaz" / "lexicon"
        assert (base / "LICENSE.open.txt").exists() and not list(base.glob("*.zip"))
        assert Lexicon("kaz", download=False).lemmatize("кітаптар") == "кітап"

    def test_first_use_downloads(self, catalog):
        assert Lexicon("kaz").layers == ["open"]

    def test_wrong_checksum(self, catalog, tmp_path):
        catalog["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="SHA-256"):
            turkicnlp.download("kaz", processors=["lexicon"])
        assert not list((tmp_path / "models").rglob("*.sqlite"))

    def test_unknown_layer(self, catalog):
        with pytest.raises(ValueError, match="layer"):
            turkicnlp.download("kaz", processors=["lexicon"], lexicon_layers=["nc"])


def test_catalog_lists_every_language():
    from turkicnlp.resources.registry import ModelRegistry

    for lang, info in ModelRegistry.load_catalog().items():
        layers = info["lexicon"]["layers"]
        assert set(layers) == {"open", "gpl", "nc"}, lang
        for layer, part in layers.items():
            assert part["url"].endswith(f"/{lang}.lexicon.{layer}.zip") and len(part["sha256"]) == 64

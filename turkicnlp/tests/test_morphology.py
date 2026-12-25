"""Tests for morphological analysis processors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from turkicnlp.models.document import Document, Sentence, Token, Word
from turkicnlp.processors.morphology import ApertiumMorphProcessor
from turkicnlp.resources.tag_mappings import load_tag_map
from turkicnlp.scripts import Script
from turkicnlp.scripts.transliterator import Transliterator


@dataclass
class _FakeTransducer:
    results: list[tuple[str, float]]

    def lookup(self, surface: str) -> list[tuple[str, float]]:
        return self.results


@dataclass
class _EchoTransducer:
    expected_surface: str
    results: list[tuple[str, float]]
    last_surface: str | None = None

    def lookup(self, surface: str) -> list[tuple[str, float]]:
        self.last_surface = surface
        if surface != self.expected_surface:
            return []
        return self.results


class TestApertiumMorphProcessor:
    def test_instantiation(self) -> None:
        proc = ApertiumMorphProcessor(lang="kaz")
        assert proc.NAME == "morph"
        assert "tokenize" in proc.REQUIRES

    def test_provides(self) -> None:
        assert "lemma" in ApertiumMorphProcessor.PROVIDES
        assert "pos" in ApertiumMorphProcessor.PROVIDES
        assert "feats" in ApertiumMorphProcessor.PROVIDES

    def test_analyze_parses_readings(self) -> None:
        proc = ApertiumMorphProcessor(lang="kaz")
        proc._analyzer = _FakeTransducer(
            results=[
                ("мектеп<n><dat><sg>", 0.5),
                ("мектеп/мектеп<n><nom><sg>", 1.0),
            ]
        )
        readings = proc._analyze("мектеп")
        assert len(readings) == 2
        assert readings[0]["lemma"] == "мектеп"
        assert readings[0]["pos"] == "n"
        assert readings[0]["feats"] == ["dat", "sg"]

    def test_analyze_strips_hfst_epsilon_marker(self) -> None:
        proc = ApertiumMorphProcessor(lang="kaz")
        proc._analyzer = _FakeTransducer(
            results=[
                ("@_EPSILON_SYMBOL_@бар<v><past><p3><sg>", 0.0),
            ]
        )
        readings = proc._analyze("барды")
        assert len(readings) == 1
        assert readings[0]["lemma"] == "бар"
        assert readings[0]["pos"] == "v"
        assert readings[0]["feats"] == ["past", "p3", "sg"]

    def test_analyze_strips_generic_internal_markers(self) -> None:
        proc = ApertiumMorphProcessor(lang="kaz")
        proc._analyzer = _FakeTransducer(
            results=[
                ("@PMATCH_BACKTRACK@бар<v><past><p3><sg>", 0.0),
            ]
        )
        readings = proc._analyze("барды")
        assert len(readings) == 1
        assert readings[0]["lemma"] == "бар"

    def test_disambiguate_prefers_weight_then_context(self) -> None:
        # With equal weights, the context scorer penalizes finite verbs outside
        # sentence-final position. Without sentence context, the verb is treated
        # as non-final, so the noun wins over the verb. The higher-weight adj loses.
        proc = ApertiumMorphProcessor(lang="kaz")
        readings = [
            {"lemma": "a", "pos": "v", "feats": ["pres"], "weight": 0.0},
            {"lemma": "b", "pos": "n", "feats": ["sg"], "weight": 0.0},
            {"lemma": "c", "pos": "adj", "feats": [], "weight": 1.0},
        ]
        best = proc._disambiguate(readings)
        # "c" loses (higher weight); among 0.0-weight readings the non-final
        # verb penalty makes the noun win.
        assert best["lemma"] == "b"

    def test_disambiguate_prefers_verb_at_sentence_end(self) -> None:
        proc = ApertiumMorphProcessor(lang="tur")
        words = [Word(id=1, text="Ali"), Word(id=2, text="gitti"), Word(id=3, text=".")]
        readings = [
            {"lemma": "git", "pos": "n", "feats": ["acc"], "weight": 0.0},
            {"lemma": "git", "pos": "v", "feats": ["past", "p3", "sg"], "weight": 0.0},
        ]
        best = proc._disambiguate(readings, sentence_words=words, word_index=2 - 1, surface_text="gitti")
        assert best["pos"] == "v"

    def test_disambiguate_penalizes_nonfinal_finite_verb(self) -> None:
        proc = ApertiumMorphProcessor(lang="tur")
        words = [Word(id=1, text="Ali"), Word(id=2, text="okula"), Word(id=3, text="gitti")]
        readings = [
            {"lemma": "ali", "pos": "v", "feats": ["imp", "p2", "sg"], "weight": 0.0},
            {"lemma": "Ali", "pos": "np", "feats": ["nom"], "weight": 0.0},
        ]
        best = proc._disambiguate(readings, sentence_words=words, word_index=0, surface_text="Ali")
        assert best["pos"] == "np"

    def test_disambiguate_third_person_defaults_to_singular(self) -> None:
        proc = ApertiumMorphProcessor(lang="kaz")
        plural = {"lemma": "кел", "pos": "v", "feats": ["iv", "ifi", "p3", "pl"], "weight": 0.0}
        singular = {"lemma": "кел", "pos": "v", "feats": ["iv", "ifi", "p3", "sg"], "weight": 0.0}
        assert proc._disambiguate([plural, singular], surface_text="келді") is singular
        assert proc._disambiguate([plural], surface_text="келділер") is plural
        # a plural noun with a third person copula is not a third person plural
        noun = {"lemma": "бала", "pos": "n", "feats": ["pl", "nom", "cop", "aor", "p3", "sg"], "weight": 0.0}
        copula_plural = {**noun, "feats": ["pl", "nom", "cop", "aor", "p3", "pl"]}
        assert proc._disambiguate([copula_plural, noun], surface_text="балалар") is noun

    def test_process_with_transliteration(self) -> None:
        proc = ApertiumMorphProcessor(lang="kaz", script=Script.LATIN)
        proc._tag_mapper = load_tag_map("kaz")
        proc._apertium_script = Script.CYRILLIC
        proc._needs_translit = True
        proc._to_fst_translit = Transliterator("kaz", Script.LATIN, Script.CYRILLIC)
        proc._from_fst_translit = Transliterator("kaz", Script.CYRILLIC, Script.LATIN)
        proc._analyzer = _EchoTransducer(
            expected_surface="мектеп",
            results=[("мектеп<n><nom><sg>", 0.0)],
        )

        word = Word(id=1, text="mektep")
        doc = Document(
            text="mektep",
            sentences=[
                Sentence(
                    text="mektep",
                    tokens=[Token(id=(1,), text="mektep", words=[word])],
                    words=[word],
                )
            ],
            script="Latn",
        )

        proc.process(doc)
        word = doc.sentences[0].words[0]
        assert word.lemma == "mektep"
        assert word.upos == "NOUN"
        assert word.feats == "Case=Nom|Number=Sing"
        assert proc._analyzer.last_surface == "мектеп"

    def test_process_forces_punct_without_lookup(self) -> None:
        proc = ApertiumMorphProcessor(lang="kaz")
        proc._tag_mapper = load_tag_map("kaz")
        proc._analyzer = _FakeTransducer(results=[])

        punct = Word(id=1, text=".")
        doc = Document(
            text=".",
            sentences=[Sentence(text=".", tokens=[Token(id=(1,), text=".", words=[punct])], words=[punct])],
            script="Cyrl",
        )

        proc.process(doc)
        out = doc.sentences[0].words[0]
        assert out.lemma == "."
        assert out.upos == "PUNCT"
        assert out.feats == "_"

    def test_fallback_for_unknown_word_tags_as_x(self) -> None:
        # When the FST returns no analyses and none of the heuristics apply,
        # the word is tagged as X (unknown). Lexicon-based fallback for known
        # closed-class items like postpositions is a planned future feature.
        proc = ApertiumMorphProcessor(lang="tur")
        proc._tag_mapper = load_tag_map("tur")
        proc._analyzer = _FakeTransducer(results=[])

        word = Word(id=1, text="ile")
        doc = Document(
            text="ile",
            sentences=[Sentence(text="ile", tokens=[Token(id=(1,), text="ile", words=[word])], words=[word])],
            script="Latn",
        )

        proc.process(doc)
        out = doc.sentences[0].words[0]
        assert out.lemma == "ile"
        assert out.upos == "X"

    def test_lookup_normalizes_apostrophe_variants(self) -> None:
        proc = ApertiumMorphProcessor(lang="uzb")
        proc._tag_mapper = load_tag_map("uzb")
        proc._analyzer = _EchoTransducer(
            expected_surface="o'g'il",
            results=[("o'g'il<n><nom><sg>", 0.0)],
        )

        word = Word(id=1, text="o‘g‘il")
        doc = Document(
            text="o‘g‘il",
            sentences=[
                Sentence(
                    text="o‘g‘il",
                    tokens=[Token(id=(1,), text="o‘g‘il", words=[word])],
                    words=[word],
                )
            ],
            script="Latn",
        )

        proc.process(doc)
        out = doc.sentences[0].words[0]
        assert proc._analyzer.last_surface == "o'g'il"
        assert out.lemma == "o'g'il"
        assert out.upos == "NOUN"

    def test_feature_cleanup_drops_verb_feats_on_propn(self) -> None:
        proc = ApertiumMorphProcessor(lang="tur")
        proc._tag_mapper = load_tag_map("tur")
        proc._analyzer = _FakeTransducer(
            results=[("Ali<np><nom><p3><aor>", 0.0)],
        )

        word = Word(id=1, text="Ali")
        doc = Document(
            text="Ali",
            sentences=[Sentence(text="Ali", tokens=[Token(id=(1,), text="Ali", words=[word])], words=[word])],
            script="Latn",
        )
        proc.process(doc)
        out = doc.sentences[0].words[0]
        assert out.upos == "PROPN"
        assert out.feats == "Case=Nom"


def test_load_from_model_folder(tmp_path: Path) -> None:
    pytest.importorskip("pyhfst")
    data = Path(__file__).parent / "data"
    for kind in ("automorf", "autogen"):
        (tmp_path / f"tur.{kind}.hfst").write_bytes((data / f"tiny.{kind}.hfst").read_bytes())
    proc = ApertiumMorphProcessor(lang="tur")
    proc.load(tmp_path)
    assert [r["lemma"] for r in proc._analyze("evler")] == ["ev"]
    assert proc.generate("ev", ["n", "pl", "nom"]) == "evler"


class TestFstFileSelection:
    """Apertium releases ship several transducers side by side."""

    @pytest.mark.parametrize(
        ("lang", "files", "expected"),
        [
            ("krc", ["krc@Seegmiller.automorf.hfst", "krc@Cyrl.automorf.hfst", "krc.automorf.hfst"], "krc.automorf.hfst"),
            ("kaz", ["kaz@Arab.automorf.hfst", "kaz@Cyrl.automorf.hfst"], "kaz@Cyrl.automorf.hfst"),
            ("uzb", ["uzb_guesser.automorf.hfst", "uzb.automorf.hfst"], "uzb.automorf.hfst"),
            ("tur", ["tur.automorf.hfst"], "tur.automorf.hfst"),
        ],
    )
    def test_main_transducer_is_chosen(self, tmp_path: Path, lang: str, files: list[str], expected: str) -> None:
        for name in files:
            (tmp_path / name).write_bytes(b"")
        proc = ApertiumMorphProcessor(lang=lang)
        assert proc._select_fst_file(tmp_path, "automorf").name == expected

    def test_no_transducer(self, tmp_path: Path) -> None:
        assert ApertiumMorphProcessor(lang="kaz")._select_fst_file(tmp_path, "automorf") is None


def test_stress_marks_are_stripped_for_lookup() -> None:
    proc = ApertiumMorphProcessor(lang="krc")
    variants = proc._lookup_variants("барды́")
    assert "барды" in variants
    # й must survive: only stress accents are removed in the first fallback.
    assert ApertiumMorphProcessor._strip_stress_marks("кий́") == "кий"


class _Transducer:
    def __init__(self, entries: dict):
        self.entries = entries

    def lookup(self, text):
        return self.entries.get(text, ())


def _apertium(lang: str, entries: dict, closed: dict | None = None) -> ApertiumMorphProcessor:
    proc = ApertiumMorphProcessor(lang)
    proc._analyzer = _Transducer(entries)
    proc._tag_mapper = load_tag_map(lang)
    proc._lexicon = closed or {}
    return proc


def _doc(lang: str, *words: str) -> Document:
    ws = [Word(id=i, text=w) for i, w in enumerate(words, 1)]
    return Document(text=" ".join(words), lang=lang, sentences=[Sentence(text=" ".join(words), words=ws)])


BEN = {
    "Ben": (("Ben<np><ant><m><nom>", 0.0),),
    "ben": (("ben<prn><pers><p1><sg><nom>", 0.0),),
    "geldi": (("gel<v><iv><ifi><p3><sg>", 0.0),),
}


def test_first_word_of_a_sentence_can_be_a_pronoun():
    proc = _apertium("tur", BEN, {"ben": [("PRON", "PronType=Prs")]})
    words = proc.process(_doc("tur", "Ben", "geldi")).words
    assert (words[0].lemma, words[0].upos) == ("ben", "PRON")


def test_capitalised_word_inside_a_sentence_stays_a_name():
    proc = _apertium("tur", BEN, {"ben": [("PRON", "PronType=Prs")]})
    assert proc.process(_doc("tur", "geldi", "Ben")).words[1].upos == "PROPN"


def test_name_without_other_reading_stays_a_name():
    proc = _apertium("tur", {"Ali": (("Ali<np><ant><m><nom>", 0.0),)})
    assert proc.process(_doc("tur", "Ali", "geldi")).words[0].upos == "PROPN"


@pytest.mark.parametrize("lang,word,lower", [("tur", "Irmak", "ırmak"), ("aze", "İşıq", "işıq"), ("uzb", "Ish", "ish")])
def test_lookup_uses_the_i_of_the_language(lang, word, lower):
    assert lower in ApertiumMorphProcessor(lang)._lookup_variants(word)


def test_tiny_weights_do_not_outrank_context():
    proc = _apertium(
        "sah",
        {"Мин": (("мин<n><nom>", -0.00039), ("мин<prn><pers><p1><sg><nom>", -0.00038))},
        {"мин": [("PRON", "PronType=Prs")]},
    )
    assert proc.process(_doc("sah", "Мин", "бардым")).words[0].upos == "PRON"

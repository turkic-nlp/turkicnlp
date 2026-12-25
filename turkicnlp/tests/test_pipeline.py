"""Tests for the Pipeline orchestrator."""

from __future__ import annotations

import pytest

from turkicnlp.pipeline import PROCESSOR_ORDER, Pipeline
from turkicnlp.processors.morphology import ApertiumMorphProcessor


class TestProcessorOrder:
    def test_canonical_order(self) -> None:
        assert "tokenize" in PROCESSOR_ORDER
        assert PROCESSOR_ORDER.index("tokenize") < PROCESSOR_ORDER.index("pos")
        assert PROCESSOR_ORDER.index("pos") < PROCESSOR_ORDER.index("depparse")

    def test_script_steps_in_order(self) -> None:
        assert "script_detect" in PROCESSOR_ORDER
        assert "transliterate" in PROCESSOR_ORDER
        assert "transliterate_back" in PROCESSOR_ORDER

    def test_embeddings_in_order(self) -> None:
        assert "embeddings" in PROCESSOR_ORDER
        assert PROCESSOR_ORDER.index("embeddings") < PROCESSOR_ORDER.index("sentiment")


class TestPipelineInit:
    def test_invalid_script_raises(self) -> None:
        with pytest.raises(ValueError, match="not available"):
            Pipeline("tur", script="Cyrl")

    def test_valid_script(self) -> None:
        # Should not raise
        pipe = Pipeline("kaz", script="Cyrl")
        assert pipe.lang == "kaz"

    def test_resolve_noncanonical_processor(self) -> None:
        pipe = Pipeline("tur", processors=None)
        resolved = pipe._resolve_dependencies(["translate"])
        assert "translate" in resolved


class TestDefaultProcessors:
    def test_optional_processors_are_not_loaded_by_default(self) -> None:
        from turkicnlp.pipeline import OPTIONAL_PROCESSORS, default_processors

        catalog = {p: {} for p in [
            "morph", "tokenize", "pos", "lemma", "depparse", "ner",
            "embeddings", "translate", "morph_neural", "feats", "asr",
        ]}
        names = default_processors(catalog)
        assert not set(names) & OPTIONAL_PROCESSORS
        assert "morph" in names and "morph_neural" not in names
        assert "tokenize" in names and "depparse" in names

    def test_morph_neural_kept_without_apertium(self) -> None:
        from turkicnlp.pipeline import default_processors

        names = default_processors({"tokenize": {}, "morph_neural": {}, "translate": {}})
        assert names == ["tokenize", "morph_neural"]


def test_runic_input_keeps_its_text_and_offsets():
    text = "𐱅𐰇𐰼𐰚 𐰉𐰆𐰑𐰣"
    doc = Pipeline("otk", processors=["tokenize"])(text)
    assert doc.text == text and doc.script == "Orkh"
    assert [w.text for w in doc.words] == text.split()
    assert [text[w.start_char:w.end_char] for w in doc.words] == text.split()


def test_ottoman_latin_input_keeps_its_text():
    doc = Pipeline("ota", processors=["tokenize"])("kitab, defter")
    assert [w.text for w in doc.words] == ["kitab", ",", "defter"]
    assert doc.script == "Latn"


def test_script_without_a_way_to_the_models_is_rejected():
    with pytest.raises(ValueError, match="no models for 'kaz' in CTS"):
        Pipeline("kaz", script="CTS")


@pytest.mark.parametrize("lang,name", [("otk", "pos"), ("gag", "depparse"), ("azb", "morph_neural")])
def test_missing_processor_is_reported_with_what_the_language_has(lang, name):
    with pytest.raises(ValueError, match="This language has: .*lemma"):
        Pipeline(lang, processors=[name])


def test_license_info_names_the_nllb_licence():
    from turkicnlp.processors.embeddings import NLLBEmbeddingsProcessor
    from turkicnlp.processors.translate import NLLBTranslateProcessor

    pipe = Pipeline("tur")
    pipe._processors = [NLLBEmbeddingsProcessor("tur"), NLLBTranslateProcessor("tur"), ApertiumMorphProcessor("tur")]
    licences = {k: v["license"] for k, v in pipe.license_info["components"].items()}
    assert licences == {"embeddings": "CC-BY-NC-4.0", "translate": "CC-BY-NC-4.0", "morph": "GPL-3.0"}

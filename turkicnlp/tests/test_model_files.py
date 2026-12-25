"""Tests for the readers of Apertium transducers and fastText models.

The expected values in ``data/`` come from the original tools (hfst 3.16, fasttext 0.9.2).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from turkicnlp.language_id import LanguageDetection
from turkicnlp.resources import downloader
from turkicnlp.resources.fasttext_model import FastTextModel
from turkicnlp.resources.registry import ModelRegistry

DATA = Path(__file__).parent / "data"


class TestTransducer:
    @pytest.fixture(autouse=True)
    def _needs_pyhfst(self):
        pytest.importorskip("pyhfst")

    @pytest.fixture
    def analyzer(self):
        from turkicnlp.resources.fst import Transducer

        return Transducer(DATA / "tiny.automorf.hfst")

    def test_analyses_in_the_order_of_hfst(self, analyzer):
        assert analyzer.lookup("ev") == (("ev<n><attr>", 0.0), ("ev<n><nom>", 0.0))
        assert analyzer.lookup("evler") == (("ev<n><pl><nom>", 0.0),)

    @pytest.mark.parametrize("word", ["evş", "şev", "e", "", "evlerе"])
    def test_words_with_other_letters_are_unknown(self, analyzer, word):
        assert analyzer.lookup(word) == ()

    def test_generation(self):
        from turkicnlp.resources.fst import Transducer

        generator = Transducer(DATA / "tiny.autogen.hfst")
        assert generator.lookup("ev<n><pl><nom>") == (("evler", 0.0),)
        assert generator.lookup("yaz<vaux>") == (("yaz", 0.0),)
        assert generator.lookup("yaz<v>") == (("yaz", 0.0),)    # three symbols, next to <vaux>
        assert generator.lookup("yaz<x>") == ()


class TestFastText:
    def test_same_vectors_as_fasttext(self):
        expected = json.loads((DATA / "tiny_fasttext.json").read_text(encoding="utf-8"))
        model = FastTextModel(DATA / "tiny_fasttext.bin")
        assert model.get_labels() == expected["labels"]
        assert model.get_output_matrix().shape == (len(expected["labels"]), 4)
        for text, vector in expected["vectors"].items():
            np.testing.assert_allclose(model.get_sentence_vector(text), vector, atol=2e-6, err_msg=text)
        with pytest.raises(ValueError, match="single line"):
            model.get_sentence_vector("a\nb")

    @pytest.mark.parametrize("mode", ["before", "after"])
    def test_language_detection(self, mode):
        lid = LanguageDetection(model_path=str(DATA / "tiny_fasttext.bin"), mode=mode)
        assert lid.predict("güzel\nkitap")[0] == ("__label__tur_Latn",)
        labels, probs = lid.predict("әдемі кітап", k=3)
        assert labels[0] == "__label__kaz_Cyrl" and probs[0] > 0.5
        assert probs.sum() == pytest.approx(1)

    def test_other_files_are_rejected(self, tmp_path):
        (tmp_path / "x.bin").write_bytes(b"\0" * 100)
        with pytest.raises(ValueError, match="Not a fastText model"):
            FastTextModel(tmp_path / "x.bin")


def test_import_does_not_load_the_model_libraries():
    code = "import sys, turkicnlp; print([m for m in ('torch', 'transformers', 'stanza') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_interrupted_download_is_repeated(tmp_path, monkeypatch):
    folder = tmp_path / "kaz" / "Cyrl" / "morph" / "apertium"
    folder.mkdir(parents=True)          # left behind by a failed download
    calls = []

    def fake(lang, processors=None, script=None, **kw):
        calls.append((lang, processors, script))
        (folder / "metadata.json").write_text("{}")

    monkeypatch.setattr(downloader, "download", fake)
    with ModelRegistry.using_dir(tmp_path):
        assert downloader.ensure_model("kaz", "morph", "apertium", "Cyrl") == folder
        assert downloader.ensure_model("kaz", "morph", "apertium", "Cyrl") == folder
    assert calls == [("kaz", ["morph"], "Cyrl")]


def test_download_uses_model_dir_for_stanza(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(downloader, "_download_stanza_model", lambda lang: seen.append(ModelRegistry.default_dir()))
    downloader.download("kaz", processors=["tokenize"], model_dir=str(tmp_path))
    assert seen == [tmp_path]

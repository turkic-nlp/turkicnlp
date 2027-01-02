"""Tests for the processor and model registries."""

from __future__ import annotations

from pathlib import Path

import pytest

from turkicnlp.resources.registry import ModelRegistry, ProcessorRegistry


class TestProcessorRegistry:
    def test_builtin_registrations(self) -> None:
        # These should be registered by _register_builtins()
        assert ProcessorRegistry.get("tokenize", "rule") is not None
        assert ProcessorRegistry.get("morph", "apertium") is not None
        assert ProcessorRegistry.get("ner", "stanza") is not None
        assert ProcessorRegistry.get("ner", "neural") is not None
        assert ProcessorRegistry.get("embeddings", "nllb") is not None
        assert ProcessorRegistry.get("translate", "nllb") is not None

    def test_unknown_processor(self) -> None:
        with pytest.raises(ValueError, match="Unknown processor"):
            ProcessorRegistry.get("nonexistent", "neural")

    def test_no_placeholders_registered(self) -> None:
        for name, backends in ProcessorRegistry._registry.items():
            for backend, cls in backends.items():
                assert cls.IMPLEMENTED, (name, backend)

    def test_unknown_backend(self) -> None:
        with pytest.raises(ValueError, match="not available"):
            ProcessorRegistry.get("tokenize", "nonexistent")

    def test_get_any(self) -> None:
        cls = ProcessorRegistry.get_any("tokenize")
        assert cls is not None


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not (ROOT / "docs").is_dir(), reason="needs the repository")
def test_language_table_matches_the_catalog():
    catalog = ModelRegistry.load_catalog()
    rows = {}
    for line in (ROOT / "docs" / "languages.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 14 and cells[1].startswith("`"):
            rows[cells[1].strip("`")] = cells
    assert rows.keys() == catalog.keys()
    for lang, info in catalog.items():
        _, _, scripts, tok, morph, pos, lemma, dep, ner, nel, emb, tra, asr, lex = rows[lang]
        assert set(scripts.split(", ")) == set(info["scripts"]["available"]), lang
        procs = next(iter(info["processors"].values()))

        def types(name):
            return {b.get("type") for b in procs.get(name, {}).get("backends", {}).values()}

        for name, cell in (("tokenize", tok), ("pos", pos), ("lemma", lemma), ("depparse", dep), ("ner", ner)):
            assert ("●" in cell) == ("stanza" in types(name)), (lang, name)
            assert ("▲" in cell) == ("stanza_custom" in types(name)), (lang, name)
        assert ("◇" in pos, "◇" in dep) == ("multilingual_glot500_model" in types("pos"),
                                            "multilingual_glot500_model" in types("depparse")), lang
        assert ("◆" in morph, "◈" in morph) == ("morph" in procs, "morph_neural" in procs), lang
        assert ("★" in emb, "★" in tra, "◎" in asr) == (
            "embeddings" in procs, "translate" in procs, "asr" in procs), lang
        assert ("◉" in ner, "◉" in nel) == ("mmbert_ner" in types("ner"), "nel" in procs), lang
        assert "▣" in lex and "lexicon" in info, lang


def test_catalog_names_only_known_backends():
    for lang, info in ModelRegistry.load_catalog().items():
        for procs in info["processors"].values():
            for name, entry in procs.items():
                if name != "asr":
                    for backend in entry["backends"]:
                        assert ProcessorRegistry.get(name, backend).IMPLEMENTED, (lang, name, backend)

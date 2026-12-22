"""Shared fixtures. Tests never download lexicon files: processors run without the lexicon
unless a test passes one."""

import pytest


@pytest.fixture(autouse=True)
def _no_lexicon(monkeypatch):
    monkeypatch.setenv("TURKICNLP_LEXICON", "off")

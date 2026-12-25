"""Shared fixtures. Tests download nothing (unless marked ``slow``): processors run without
the lexicon unless a test passes one, and a download attempt fails at once."""

import urllib.request

import pytest


@pytest.fixture(autouse=True)
def _no_lexicon(monkeypatch):
    monkeypatch.setenv("TURKICNLP_LEXICON", "off")


@pytest.fixture(autouse=True)
def _no_downloads(request, monkeypatch):
    if request.node.get_closest_marker("slow"):
        return

    original = urllib.request.urlretrieve

    def refuse(url, *args, **kwargs):
        if str(url).startswith("file:"):
            return original(url, *args, **kwargs)
        raise OSError(f"Tests must not download files: {url}")

    monkeypatch.setattr(urllib.request, "urlretrieve", refuse)

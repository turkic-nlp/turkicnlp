"""Download of the name model and of the linker with its knowledge base.

Both are shared by all languages and kept once, under ``<models>/multilingual/<name>/``. They are
built in https://github.com/turkic-nlp/media-analytics (``ner_linker/package.py``) and attached to
a release of TurkicNLP. A published file never changes: a new version has a new name, so an
upgraded library fetches it by itself.
"""

from __future__ import annotations

import shutil
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from turkicnlp.resources.downloader import _fetch, _progress_hook, _sha256
from turkicnlp.resources.registry import ModelRegistry

#: Languages of both components (ISO 639-3).
ENTITY_LANGUAGES: tuple[str, ...] = (
    "alt", "azb", "aze", "bak", "chv", "crh", "gag", "kaa", "kaz", "kir", "kjh",
    "krc", "kum", "nog", "sah", "tat", "tuk", "tur", "tyv", "uig", "uzb",
)

RELEASE = "https://github.com/turkic-nlp/turkicnlp/releases/download/v0.7.0/"


@dataclass(frozen=True)
class Archive:
    """A zip file of the release: its checksum and the files that are needed from it."""

    name: str
    sha256: str
    files: tuple[str, ...]
    size_mb: int
    title: str
    license: str

    @property
    def url(self) -> str:
        return f"{RELEASE}{self.name}.zip"


ARCHIVES: dict[str, Archive] = {
    "ner": Archive(
        name="turkic-news-ner-mmbert-v0.1.0",
        sha256="8e2431c1f6c84fff3812d88a3c726fac42d94142546f2a29bfbde237958a1fc5",
        files=("config.json", "model.safetensors", "tokenizer.json"),
        size_mb=573,
        title="name model for 21 languages",
        license="Apache-2.0",
    ),
    "nel": Archive(
        name="turkic-news-linker-v0.1.0",
        sha256="a37f62b8c004c5fcd07c633e152e81065ad65da61b6871b094055e4ecbc6c2b8",
        files=("kb.sqlite", "linker.npz", "linker.json"),
        size_mb=197,
        title="entity linker with its knowledge base",
        license="CC-BY-SA-4.0",
    ),
}

_LOCK = threading.Lock()


def ensure_archive(kind: str, folder: Optional[str] = None, force: bool = False) -> Path:
    """Folder with the files of ``kind`` (``ner`` or ``nel``), downloaded if they are missing.

    Args:
        kind: ``ner`` for the name model, ``nel`` for the linker.
        folder: A folder of your own with these files; nothing is downloaded then.
        force: Download again even if the files are there.

    Raises:
        FileNotFoundError: If a file is missing in ``folder``.
        ValueError: If the checksum of the download is wrong.
    """
    archive = ARCHIVES[kind]
    if folder:
        own = Path(folder).expanduser()
        missing = [f for f in archive.files if not (own / f).exists()]
        if missing:
            raise FileNotFoundError(f"Not in {own}: {', '.join(missing)}")
        return own
    dest = ModelRegistry.default_dir() / "multilingual" / archive.name
    with _LOCK:
        if not force and all((dest / f).exists() for f in archive.files):
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  ↓ Downloading the {archive.title} ({archive.license}, {archive.size_mb} MB)")
        packed = dest.with_name(archive.name + ".zip")
        part = dest.with_name(archive.name + ".part")
        try:
            _fetch(archive.url, packed, reporthook=_progress_hook)
            actual = _sha256(packed)
            if actual != archive.sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {archive.url}: expected {archive.sha256}, got {actual}"
                )
            # Unpacked next to its place and renamed at the end, so a folder is always complete.
            shutil.rmtree(part, ignore_errors=True)
            part.mkdir()
            with zipfile.ZipFile(packed) as zf:
                for name in zf.namelist():
                    if "/" in name or "\\" in name:
                        continue
                    with zf.open(name) as src, open(part / name, "wb") as out:
                        shutil.copyfileobj(src, out, 1024 * 1024)
            lost = [f for f in archive.files if not (part / f).exists()]
            if lost:
                raise ValueError(f"Not in {archive.url}: {', '.join(lost)}")
            shutil.rmtree(dest, ignore_errors=True)
            part.replace(dest)
        finally:
            packed.unlink(missing_ok=True)
            shutil.rmtree(part, ignore_errors=True)
    return dest

"""
Model and FST data download manager for TurkicNLP.

Downloads neural model archives and Apertium FST transducers on demand.
Apertium data (GPL-3.0) is stored separately with license files alongside.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

from turkicnlp.resources.registry import ModelRegistry


def download(
    lang: str,
    processors: list[str] | None = None,
    script: str | None = None,
    model_dir: str | None = None,
    force: bool = False,
    lexicon_layers: Iterable[str] = ("open",),
) -> None:
    """Download models, FST data and the lexicon for a language.

    Apertium FST files are GPL-3.0 licensed and stored separately from
    the Apache-2.0 library code. The TurkicLex lexicon (processor name
    ``lexicon``) has an open part (CC BY-SA 4.0) and two add-ons.

    Args:
        lang: ISO 639-3 language code.
        processors: Processors to download. ``None`` downloads all available.
        script: Script to download for (e.g. ``Cyrl``). ``None`` downloads all.
        model_dir: Override default model directory.
        force: Re-download even if already present.
        lexicon_layers: Licence layers of the lexicon: ``open`` (default),
            ``gpl`` (GPL-3.0) and ``nc`` (CC BY-NC-SA 4.0).
    """
    # Stanza, Glot500 and NLLB take the folder from the registry.
    with ModelRegistry.using_dir(model_dir):
        _download(lang, processors, script, force, lexicon_layers)


def _download(
    lang: str,
    processors: list[str] | None,
    script: str | None,
    force: bool,
    lexicon_layers: Iterable[str],
) -> None:
    catalog = ModelRegistry.load_catalog()
    if lang not in catalog:
        raise ValueError(
            f"Language '{lang}' not found in catalog. "
            f"Available: {list(catalog.keys())}"
        )

    lang_info = catalog[lang]
    if lang_info.get("lexicon") and (processors is None or "lexicon" in processors):
        try:
            download_lexicon(lang, lexicon_layers, force=force)
        except OSError as exc:
            if processors is not None:
                raise
            print(f"  ! Lexicon for {lang} not downloaded ({exc}); continuing without it")
        if processors is not None and set(processors) == {"lexicon"}:
            return
    processors_section = lang_info.get("processors", {})
    if not processors_section:
        raise ValueError(f"No processors listed for language '{lang}'.")

    scripts_to_download = []
    if script:
        if script not in processors_section:
            raise ValueError(
                f"Script '{script}' not found for language '{lang}'. "
                f"Available: {list(processors_section.keys())}"
            )
        scripts_to_download = [script]
    else:
        scripts_to_download = list(processors_section.keys())

    base_dir = ModelRegistry.default_dir()
    base_dir.mkdir(parents=True, exist_ok=True)
    stanza_checked: set[str] = set()
    stanza_custom_checked: set[str] = set()
    hf_checked: set[str] = set()
    shared_checked: set[str] = set()

    for scr in scripts_to_download:
        proc_data = processors_section.get(scr, {})
        for proc_name, proc_info in proc_data.items():
            if processors and proc_name not in processors:
                continue
            if not isinstance(proc_info, dict):
                continue
            backends = proc_info.get("backends", {})
            for backend_name, backend_info in backends.items():
                if not isinstance(backend_info, dict):
                    continue
                backend_type = backend_info.get("type")
                if backend_type == "huggingface_seq2seq":
                    model_name = str(backend_info.get("model_name", ""))
                    if model_name and model_name in hf_checked:
                        continue
                    _download_huggingface_seq2seq(
                        lang, scr, proc_name, backend_info, base_dir, force
                    )
                    if model_name:
                        hf_checked.add(model_name)
                    continue

                dest = base_dir / lang / scr / proc_name / backend_name
                if backend_type == "apertium_fst":
                    if (dest / "metadata.json").exists() and not force:
                        continue
                    dest.mkdir(parents=True, exist_ok=True)
                    print(f"  ↓ Downloading Apertium FST for {lang}/{scr}/{proc_name} (apertium)")
                    _download_apertium_fst(lang, scr, proc_name, backend_info, dest)
                elif backend_type == "neural_model":
                    if (dest / "metadata.json").exists() and not force:
                        continue
                    dest.mkdir(parents=True, exist_ok=True)
                    print(
                        f"  ↓ Downloading neural model for {lang}/{scr}/{proc_name} "
                        f"(backend={backend_name})"
                    )
                    _download_neural_model(lang, scr, proc_name, backend_info, dest)
                elif backend_type == "stanza_custom":
                    if lang not in stanza_custom_checked:
                        dest_dir = base_dir / "stanza_custom" / lang
                        if dest_dir.exists() and any(dest_dir.iterdir()):
                            print(f"  → Loading Stanza models for {lang} from {dest_dir}")
                        else:
                            print(f"  ↓ Downloading Stanza models for {lang}")
                        stanza_custom_checked.add(lang)
                    _download_stanza_custom_model(
                        lang, proc_name, backend_info, base_dir, force
                    )
                elif backend_type == "stanza":
                    # Keep Stanza assets only in ~/.turkicnlp/models/stanza/.
                    # Clean up legacy empty per-processor stanza dirs.
                    if dest.exists():
                        try:
                            if dest.is_dir() and not any(dest.iterdir()):
                                dest.rmdir()
                        except OSError:
                            pass
                    if lang in stanza_checked:
                        continue
                    _download_stanza_model(lang)
                    stanza_checked.add(lang)
                elif backend_type == "multilingual_glot500_model":
                    # Shared model: checkpoint + backbone downloaded once centrally.
                    from turkicnlp.processors.multilingual_backend import (
                        _MultilingualParserManager,
                    )
                    _MultilingualParserManager.ensure_downloaded()
                    continue
                elif backend_type == "multilingual_glot500_morph":
                    # Shared morph model: checkpoint + backbone downloaded once centrally.
                    try:
                        from turkicnlp.processors.multilingual_morph_backend import (
                            _MorphAnalyzerManager,
                        )
                        _MorphAnalyzerManager.ensure_downloaded()
                    except (ImportError, OSError, ValueError) as exc:
                        import logging
                        logging.getLogger(__name__).warning(
                            "Morph analyzer checkpoint not available: %s", exc
                        )
                    continue
                elif backend_type in ("mmbert_ner", "entity_linker"):
                    # Shared by all languages: downloaded once.
                    from turkicnlp.entities.files import ensure_archive

                    if backend_type not in shared_checked:
                        ensure_archive("ner" if backend_type == "mmbert_ner" else "nel", force=force)
                        shared_checked.add(backend_type)
                    continue
                elif backend_type == "omniasr":
                    # Large (gigabytes): fetched when the model is first loaded.
                    continue
                elif backend_type in ("rule", "builtin", "regex", "lexicon"):
                    # Built-in processors (e.g. rule tokenizers) have no external assets.
                    continue
                else:
                    raise ValueError(
                        f"Unknown backend type '{backend_type}' for "
                        f"{lang}/{scr}/{proc_name}/{backend_name}"
                    )


def ensure_model(lang: str, proc_name: str, backend: str, script: str) -> Path:
    """Folder of an Apertium or neural model; downloaded if it is missing or incomplete."""
    try:
        path = ModelRegistry.get_model_path(lang, proc_name, backend, script=script)
        # ``metadata.json`` is written last: without it a download was interrupted.
        # Folders that a user filled by hand have only the transducer.
        if (path / "metadata.json").exists() or any(path.glob("*.hfst")):
            return path
    except FileNotFoundError:
        pass
    download(lang, processors=[proc_name], script=script)
    return ModelRegistry.get_model_path(lang, proc_name, backend, script=script)


def download_lexicon(
    lang: str,
    layers: Iterable[str] = ("open",),
    model_dir: str | None = None,
    force: bool = False,
) -> Path:
    """Download the TurkicLex lexicon files of a language.

    Args:
        lang: ISO 639-3 language code.
        layers: Licence layers (``open``, ``gpl``, ``nc``).
        model_dir: Override default model directory.
        force: Download again even if the files are there.

    Returns:
        The folder with the files, ``<models>/<lang>/lexicon/``.
    """
    layers = [layers] if isinstance(layers, str) else list(layers)
    info = ModelRegistry.load_catalog().get(lang, {}).get("lexicon")
    if not info:
        raise ValueError(f"No lexicon available for '{lang}'.")
    base = Path(model_dir) if model_dir else ModelRegistry.default_dir()
    dest = base / lang / "lexicon"
    for layer in layers:
        part = info["layers"].get(layer)
        if part is None:
            raise ValueError(f"Unknown lexicon layer '{layer}'. Available: {', '.join(info['layers'])}")
        target = dest / f"{lang}.lexicon.{layer}.sqlite"
        stamp = dest / f"{layer}.version"
        # A newer catalog brings newer files: compare the version, not only the name.
        if target.exists() and not force and (
            stamp.exists() and stamp.read_text().strip() == part["sha256"]
        ):
            continue
        dest.mkdir(parents=True, exist_ok=True)
        size = f", {part['size_mb']:.0f} MB" if part.get("size_mb", 0) >= 1 else ""
        print(f"  ↓ Downloading lexicon for {lang} ({layer} layer, {part['license']}{size})")
        archive = dest / f"{layer}.zip"
        _fetch(part["url"], archive, reporthook=_progress_hook)
        try:
            actual = _sha256(archive)
            if actual != part["sha256"]:
                raise ValueError(
                    f"SHA-256 mismatch for {archive}: expected {part['sha256']}, got {actual}"
                )
            with zipfile.ZipFile(archive) as zf:
                # Unpack next to the target and rename, so that a half-written
                # file is never opened.
                tmp = target.with_name(target.name + ".part")
                with zf.open(target.name) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
                for name in zf.namelist():
                    if name.endswith(".txt") and "/" not in name:
                        (dest / name).write_bytes(zf.read(name))
                tmp.replace(target)
            stamp.write_text(part["sha256"] + "\n")
        finally:
            archive.unlink(missing_ok=True)
    return dest


def list_languages() -> list[dict]:
    """List all supported languages with available processors and licenses.

    Returns:
        List of dicts with keys ``code``, ``name``, ``scripts``, ``processors``.
    """
    catalog = ModelRegistry.load_catalog()
    result = []
    for code, info in sorted(catalog.items()):
        entry = {
            "code": code,
            "name": info.get("name", code),
            "scripts": info.get("scripts", {}).get("available", []),
            "processors": {},
        }
        for scr, procs in info.get("processors", {}).items():
            entry["processors"][scr] = {}
            for proc_name, proc_info in procs.items():
                if isinstance(proc_info, dict):
                    entry["processors"][scr][proc_name] = {
                        "backends": list(proc_info.get("backends", {}).keys()),
                        "default": proc_info.get("default"),
                    }
        result.append(entry)
    return result


def list_processors(lang: str) -> dict[str, list[str]]:
    """List available processors and backends for a language.

    Args:
        lang: ISO 639-3 language code.

    Returns:
        Dict mapping processor names to lists of available backends.
    """
    catalog = ModelRegistry.load_catalog()
    if lang not in catalog:
        raise ValueError(
            f"Language '{lang}' not found in catalog. "
            f"Available: {list(catalog.keys())}"
        )
    processors_section = catalog[lang].get("processors", {})
    result: dict[str, set[str]] = {}
    for procs in processors_section.values():
        for proc_name, proc_info in procs.items():
            if isinstance(proc_info, dict):
                backends = list(proc_info.get("backends", {}).keys())
                result.setdefault(proc_name, set()).update(backends)
    if catalog[lang].get("lexicon"):
        result["lexicon"] = {"turkiclex"}
    return {k: sorted(v) for k, v in result.items()}


def list_scripts(lang: str) -> dict:
    """Show available scripts and per-script processors for a language.

    Args:
        lang: ISO 639-3 language code.

    Returns:
        Dict with keys ``available``, ``primary``, ``processors``.
    """
    catalog = ModelRegistry.load_catalog()
    if lang not in catalog:
        raise ValueError(
            f"Language '{lang}' not found in catalog. "
            f"Available: {list(catalog.keys())}"
        )
    info = catalog[lang]
    return {
        "available": info.get("scripts", {}).get("available", []),
        "primary": info.get("scripts", {}).get("primary"),
        "processors": info.get("processors", {}),
    }


def _download_apertium_fst(
    lang: str, script: str, proc_name: str, backend_info: dict, dest: Path
) -> None:
    """Download Apertium FST files (GPL-3.0) with license isolation."""
    url = backend_info.get("url")
    if not url:
        raise FileNotFoundError(
            f"No download URL configured for {lang}/{script}/{proc_name}/apertium. "
            "Update the catalog with precompiled FST URLs."
        )

    archive_path = dest / "apertium_fst.zip"
    _fetch(url, archive_path, reporthook=_progress_hook)

    expected_sha = backend_info.get("sha256")
    if expected_sha:
        actual_sha = _sha256(archive_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {archive_path}: expected {expected_sha}, got {actual_sha}"
            )

    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(dest)

    try:
        archive_path.unlink()
    except FileNotFoundError:
        pass

    # Normalize layout if archive contains a nested dist/<lang>/ directory.
    nested = dest / "dist" / lang
    if nested.exists():
        for item in nested.iterdir():
            target = dest / item.name
            if target.exists():
                if target.is_dir():
                    continue
                target.unlink()
            if item.is_dir():
                continue
            item.replace(target)
        # Clean up empty directories
        try:
            (dest / "dist").rmdir()
        except OSError:
            pass

    metadata = {
        "lang": lang,
        "script": backend_info.get("script", script),
        "backend": "apertium",
        "source": backend_info.get("source"),
        "license": backend_info.get("license", "GPL-3.0-or-later"),
        "type": "apertium_fst",
    }
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

def _download_neural_model(
    lang: str, script: str, proc_name: str, backend_info: dict, dest: Path
) -> None:
    """Download a neural model archive."""
    url = backend_info.get("url")
    if not url:
        raise FileNotFoundError(
            f"No download URL configured for {lang}/{script}/{proc_name}. "
            "Update the catalog with model URLs."
        )
    archive_path = dest / "model.zip"
    print(f"  ↓ Downloading model for {lang}/{script}/{proc_name} from {url}")
    _fetch(url, archive_path, reporthook=_progress_hook)

    expected_sha = backend_info.get("sha256")
    if expected_sha:
        actual_sha = _sha256(archive_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {archive_path}: expected {expected_sha}, got {actual_sha}"
            )

    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(dest)

    try:
        archive_path.unlink()
    except FileNotFoundError:
        pass

    metadata = {
        "lang": lang,
        "script": script,
        "backend": backend_info.get("backend", "neural"),
        "source": backend_info.get("source"),
        "license": backend_info.get("license", "Apache-2.0"),
        "type": "neural_model",
    }
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def _download_huggingface_seq2seq(
    lang: str,
    script: str,
    proc_name: str,
    backend_info: dict,
    base_dir: Path,
    force: bool,
) -> None:
    """Download and persist a shared Hugging Face seq2seq model as files only."""
    model_name = backend_info.get("model_name")
    src_lang = backend_info.get("src_lang")
    if not model_name or not src_lang:
        raise ValueError(
            "Missing model_name/src_lang for "
            f"{lang}/{script}/{proc_name}/{backend_info.get('type')}"
        )

    shared_dir = base_dir / "huggingface" / model_name.replace("/", "--")
    if hf_snapshot_complete(shared_dir) and not force:
        # Cached: nothing to download and nothing to load into memory.
        return

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Downloading NLLB models requires `huggingface_hub` (or `transformers`). "
            "Install with: pip install torch transformers"
        ) from exc

    print(f"  ↓ Downloading {model_name} Hugging Face files")
    shared_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=model_name,
        local_dir=str(shared_dir),
        force_download=force,
    )
    (shared_dir / HF_COMPLETE_MARKER).write_text("ok\n")


def download_stanza_custom(lang: str, proc_catalog: dict, base_dir: Path | None = None) -> None:
    """Download the missing files of all custom Stanza models of a language.

    Args:
        lang: ISO 639-3 language code.
        proc_catalog: Catalog section of the language and script (processor -> entry).
        base_dir: Model directory; the default one if ``None``.
    """
    base_dir = base_dir or ModelRegistry.default_dir()
    folder = base_dir / "stanza_custom" / lang
    for proc_name, proc_info in proc_catalog.items():
        info = proc_info.get("backends", {}).get("stanza", {}) if isinstance(proc_info, dict) else {}
        if info.get("type") != "stanza_custom":
            continue
        names = [info.get("filename", f"{proc_name}.pt"), info.get("pretrain_filename")]
        if not all((folder / name).exists() for name in names if name):
            _download_stanza_custom_model(lang, proc_name, info, base_dir, force=False)


def _download_stanza_custom_model(
    lang: str,
    proc_name: str,
    backend_info: dict,
    base_dir: Path,
    force: bool,
) -> None:
    """Download a custom-trained Stanza model file.

    Custom Stanza models are individual ``.pt`` files hosted outside the
    official Stanza model hub. They are stored at::

        {base_dir}/stanza_custom/{lang}/{filename}

    Args:
        lang: ISO 639-3 language code.
        proc_name: Processor name (e.g. ``tokenize``, ``pos``).
        backend_info: Catalog entry with ``url``, ``sha256``, ``filename``.
        base_dir: Base model directory.
        force: Re-download even if already present.
    """
    import importlib.util

    if importlib.util.find_spec("stanza") is None:
        raise ImportError(
            "Stanza is required for the custom Stanza models of "
            f"'{lang}'. Install it with: pip install 'stanza<1.12'"
        )
    dest_dir = base_dir / "stanza_custom" / lang
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Download the main model file
    filename = backend_info.get("filename", f"{proc_name}.pt")
    dest_file = dest_dir / filename
    url = backend_info.get("url")
    if not url:
        raise FileNotFoundError(
            f"No download URL for custom Stanza model {lang}/{proc_name}."
        )
    if not dest_file.exists() or force:
        print(f"    ↓ {filename}")
        _fetch(url, dest_file, reporthook=_progress_hook)
        expected_sha = backend_info.get("sha256")
        if expected_sha:
            actual_sha = _sha256(dest_file)
            if actual_sha != expected_sha:
                dest_file.unlink()
                raise ValueError(
                    f"SHA-256 mismatch for {dest_file}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

    # Download pretrain file if specified (shared across pos/depparse)
    pretrain_parts = backend_info.get("pretrain_parts")
    pretrain_url = backend_info.get("pretrain_url")
    if pretrain_parts:
        pretrain_filename = backend_info.get("pretrain_filename", "pretrain.pt")
        pretrain_file = dest_dir / pretrain_filename
        if not pretrain_file.exists() or force:
            part_paths: list[Path] = []
            for part in pretrain_parts:
                part_url = part.get("url")
                if not part_url:
                    raise ValueError(
                        f"Missing pretrain part URL for custom Stanza model {lang}."
                    )
                part_name = part.get("filename") or Path(part_url).name
                part_file = dest_dir / part_name
                if not part_file.exists() or force:
                    print(f"    ↓ {part_name}")
                    _fetch(
                        part_url, part_file, reporthook=_progress_hook
                    )
                    expected_sha = part.get("sha256")
                    if expected_sha:
                        actual_sha = _sha256(part_file)
                        if actual_sha != expected_sha:
                            part_file.unlink()
                            raise ValueError(
                                f"SHA-256 mismatch for {part_file}: "
                                f"expected {expected_sha}, got {actual_sha}"
                            )
                part_paths.append(part_file)
            print(f"    → Merging {len(part_paths)} parts into {pretrain_filename}")
            _merge_files(part_paths, pretrain_file)
            for part_path in part_paths:
                if part_path.exists():
                    part_path.unlink()
            pretrain_sha = backend_info.get("pretrain_sha256")
            if pretrain_sha:
                actual_sha = _sha256(pretrain_file)
                if actual_sha != pretrain_sha:
                    pretrain_file.unlink()
                    raise ValueError(
                        f"SHA-256 mismatch for {pretrain_file}: "
                        f"expected {pretrain_sha}, got {actual_sha}"
                    )
    elif pretrain_url:
        pretrain_filename = backend_info.get("pretrain_filename", "pretrain.pt")
        pretrain_file = dest_dir / pretrain_filename
        if not pretrain_file.exists() or force:
            print(f"    ↓ {pretrain_filename}")
            _fetch(
                pretrain_url, pretrain_file, reporthook=_progress_hook
            )
            pretrain_sha = backend_info.get("pretrain_sha256")
            if pretrain_sha:
                actual_sha = _sha256(pretrain_file)
                if actual_sha != pretrain_sha:
                    pretrain_file.unlink()
                    raise ValueError(
                        f"SHA-256 mismatch for {pretrain_file}: "
                        f"expected {pretrain_sha}, got {actual_sha}"
                    )


def _download_stanza_model(lang: str) -> None:
    """Download Stanza models into the shared model directory.

    Skips custom-trained languages (e.g. Uzbek) whose models are
    downloaded individually via :func:`_download_stanza_custom_model`.
    """
    from turkicnlp.processors.stanza_backend import _is_custom_stanza

    if _is_custom_stanza(lang):
        return

    try:
        import stanza
    except ImportError as exc:
        raise ImportError(
            "Stanza is required for the 'stanza' backend. "
            "Install it with: pip install 'stanza<1.12'"
        ) from exc

    from turkicnlp.processors.stanza_backend import _get_stanza_lang
    from turkicnlp.resources.registry import ModelRegistry

    stanza_lang = _get_stanza_lang(lang)
    stanza_dir = ModelRegistry.default_dir() / "stanza"
    lang_dir = stanza_dir / stanza_lang
    if lang_dir.exists():
        print(f"  → Loading Stanza models for {lang} ({stanza_lang}) from {lang_dir}")
    else:
        print(f"  ↓ Downloading Stanza models for {lang} ({stanza_lang})")
    try:
        stanza.download(stanza_lang, model_dir=str(stanza_dir), logging_level="WARNING")
    except TypeError:
        stanza.download(stanza_lang, dir=str(stanza_dir), logging_level="WARNING")


def _fetch(url: str, dest, reporthook=None) -> None:
    """Download ``url`` to ``dest`` atomically.

    The data goes to ``<dest>.part`` first and is renamed only when the
    transfer finished, so an interrupted download never looks complete.
    """
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".part")
    try:
        urllib.request.urlretrieve(url, tmp, reporthook=reporthook)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


HF_COMPLETE_MARKER = ".turkicnlp_complete"


def hf_snapshot_complete(directory) -> bool:
    """``True`` when a Hugging Face snapshot in ``directory`` finished downloading.

    New downloads write :data:`HF_COMPLETE_MARKER` at the end. Older caches
    without the marker count as complete when ``config.json`` and a weights
    file exist and no ``*.incomplete`` file is left.
    """
    d = Path(directory)
    if (d / HF_COMPLETE_MARKER).exists():
        return True
    if not (d / "config.json").exists():
        return False
    weights = any(d.glob("*.safetensors")) or any(d.glob("*.bin")) or any(d.glob("*.pt"))
    if not weights:
        return False
    return not any(d.rglob("*.incomplete"))


def _sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _merge_files(parts: list[Path], output_path: Path) -> None:
    """Merge binary file parts into a single output file."""
    tmp_path = output_path.with_name(f"{output_path.name}.tmp")
    try:
        with tmp_path.open("wb") as out_f:
            for part in parts:
                with part.open("rb") as in_f:
                    for chunk in iter(lambda: in_f.read(1024 * 1024), b""):
                        out_f.write(chunk)
        tmp_path.replace(output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


_last_percent = -1


def _progress_hook(count: int, block_size: int, total_size: int) -> None:
    """Simple download progress indicator."""
    global _last_percent
    percent = min(int(count * block_size * 100 / total_size), 100) if total_size > 0 else 0
    if percent == _last_percent and count:
        return          # called for every 8 KB: print a number only once
    _last_percent = percent
    print(f"\r  {percent}%", end="", flush=True)
    if percent >= 100:
        print()

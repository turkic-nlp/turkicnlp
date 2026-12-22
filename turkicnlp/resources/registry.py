"""
Processor and Model registries for TurkicNLP.

:class:`ProcessorRegistry` maps processor names + backends to their
implementing classes. :class:`ModelRegistry` manages model discovery,
download, and path resolution with script-aware directory layout.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from pathlib import Path
from typing import Optional

DEFAULT_MODEL_DIR = Path.home() / ".turkicnlp" / "models"


class ModelRegistry:
    """Manages model discovery, download, and path resolution.

    Models are stored at::

        ~/.turkicnlp/models/{lang}/{script}/{processor}/{backend}/

    The :envvar:`TURKICNLP_MODELS_DIR` environment variable overrides
    the default location.
    """

    _catalog: Optional[dict] = None
    CATALOG_URL = (
        "https://raw.githubusercontent.com/turkic-nlp/turkicnlp/main/"
        "turkicnlp/resources/catalog.json"
    )
    _dir_override = threading.local()

    @classmethod
    def default_dir(cls) -> Path:
        """Return the model directory.

        Precedence: :meth:`using_dir` (e.g. ``Pipeline(model_dir=...)``), then
        the :envvar:`TURKICNLP_MODELS_DIR` environment variable, then
        ``~/.turkicnlp/models``.
        """
        override = getattr(cls._dir_override, "path", None)
        if override:
            return Path(override)
        env_dir = os.environ.get("TURKICNLP_MODELS_DIR")
        return Path(env_dir) if env_dir else DEFAULT_MODEL_DIR

    @classmethod
    @contextlib.contextmanager
    def using_dir(cls, path):
        """Temporarily use ``path`` as model directory (in this thread)."""
        if not path:
            yield
            return
        previous = getattr(cls._dir_override, "path", None)
        cls._dir_override.path = str(Path(path).expanduser())
        try:
            yield
        finally:
            cls._dir_override.path = previous

    @classmethod
    def get_model_path(
        cls,
        lang: str,
        processor: str,
        backend: str,
        script: Optional[str] = None,
    ) -> Path:
        """Return local path to a model. Raises if not downloaded.

        Args:
            lang: Language code.
            processor: Processor name.
            backend: Backend name.
            script: Script code (e.g. ``Cyrl``). If ``None``, omits script level.

        Raises:
            FileNotFoundError: If the model is not present locally.
        """
        if script:
            path = cls.default_dir() / lang / script / processor / backend
        else:
            path = cls.default_dir() / lang / processor / backend
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found: {path}. "
                f"Run: turkicnlp.download('{lang}'"
                + (f", script='{script}'" if script else "")
                + ")"
            )
        return path

    @classmethod
    def load_catalog(cls) -> dict:
        """Load the model catalog.

        The catalog packaged with the installed version is used, so upgrading
        the library always brings its catalog. A ``catalog.json`` in the model
        directory is only used when the packaged one is missing, or when the
        :envvar:`TURKICNLP_CATALOG` environment variable points to a file.

        Returns:
            The catalog dictionary.
        """
        if cls._catalog is not None:
            return cls._catalog
        env_catalog = os.environ.get("TURKICNLP_CATALOG")
        if env_catalog:
            with open(env_catalog, encoding="utf-8") as f:
                cls._catalog = json.load(f)
            return cls._catalog
        cls._catalog = cls._load_packaged_catalog()
        if cls._catalog is None:
            catalog_path = cls.default_dir() / "catalog.json"
            if catalog_path.exists():
                with open(catalog_path, encoding="utf-8") as f:
                    cls._catalog = json.load(f)
            else:
                cls._catalog = cls._fetch_remote_catalog()
        return cls._catalog

    @classmethod
    def _fetch_remote_catalog(cls) -> dict:
        """Download catalog from remote."""
        import urllib.request

        catalog_url = os.environ.get("TURKICNLP_CATALOG_URL", cls.CATALOG_URL)
        catalog_path = cls.default_dir() / "catalog.json"
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(catalog_url, catalog_path)
        with open(catalog_path) as f:
            return json.load(f)

    @classmethod
    def _load_packaged_catalog(cls) -> Optional[dict]:
        """Load catalog bundled in the package, if present."""
        try:
            from importlib import resources
        except ImportError:
            return None

        try:
            text = resources.files("turkicnlp.resources").joinpath("catalog.json").read_text(
                encoding="utf-8"
            )
        except (FileNotFoundError, ModuleNotFoundError, AttributeError):
            return None
        return json.loads(text)


class ProcessorRegistry:
    """Maps processor names + backends to their implementing classes.

    New processors self-register via :meth:`register`.
    """

    _registry: dict[str, dict[str, type]] = {}

    @classmethod
    def register(cls, name: str, backend: str, proc_class: type) -> None:
        """Register a processor implementation.

        Args:
            name: Processor name (e.g. ``tokenize``, ``pos``).
            backend: Backend identifier (e.g. ``rule``, ``neural``, ``apertium``).
            proc_class: The processor class.
        """
        if name not in cls._registry:
            cls._registry[name] = {}
        cls._registry[name][backend] = proc_class

    @classmethod
    def get(cls, name: str, backend: str) -> type:
        """Get a specific processor class by name and backend.

        Raises:
            ValueError: If processor or backend is not registered.
        """
        if name not in cls._registry:
            raise ValueError(f"Unknown processor: {name}")
        if backend not in cls._registry[name]:
            raise ValueError(
                f"Backend '{backend}' not available for processor '{name}'. "
                f"Available: {list(cls._registry[name].keys())}"
            )
        return cls._registry[name][backend]

    @classmethod
    def implemented_backends(cls, name: str) -> list[str]:
        """Registered backends of ``name`` that are implemented (no placeholders)."""
        return [
            b for b, c in cls._registry.get(name, {}).items()
            if getattr(c, "IMPLEMENTED", True)
        ]

    @classmethod
    def get_any(cls, name: str) -> type:
        """Get an implementation of a processor, preferring implemented ones."""
        if name not in cls._registry:
            raise ValueError(f"Unknown processor: {name}")
        implemented = cls.implemented_backends(name)
        if implemented:
            return cls._registry[name][implemented[0]]
        return next(iter(cls._registry[name].values()))

    @classmethod
    def available_for(
        cls, lang: str, script: Optional[str] = None
    ) -> dict[str, list[str]]:
        """Return which processors are available for a language/script.

        Returns:
            Dict mapping processor names to lists of available backends.
        """
        catalog = ModelRegistry.load_catalog()
        if lang not in catalog:
            raise ValueError(
                f"Language '{lang}' not found. "
                f"Available: {list(catalog.keys())}"
            )
        lang_info = catalog[lang]
        processors_section = lang_info.get("processors", {})

        if script and script in processors_section:
            proc_data = processors_section[script]
        elif processors_section:
            first_key = next(iter(processors_section))
            proc_data = processors_section[first_key]
        else:
            return {}

        result: dict[str, list[str]] = {}
        for proc_name, proc_info in proc_data.items():
            if isinstance(proc_info, dict) and "backends" in proc_info:
                backends = list(proc_info["backends"].keys())
                result[proc_name] = backends
        return result


def _register_builtins() -> None:
    """Register all built-in processor implementations."""
    from turkicnlp.processors.tokenizer import RegexTokenizer, NeuralTokenizer
    from turkicnlp.processors.tokenizer_arabic import ArabicScriptTokenizer
    from turkicnlp.processors.morphology import (
        ApertiumMorphProcessor,
        NeuralMorphProcessor,
    )
    from turkicnlp.processors.pos_tagger import NeuralPOSTagger
    from turkicnlp.processors.lemmatizer import DictionaryLemmatizer, NeuralLemmatizer
    from turkicnlp.processors.lexicon import LexiconProcessor
    from turkicnlp.processors.dep_parser import BiaffineDepParser
    from turkicnlp.processors.mwt import MWTProcessor
    from turkicnlp.processors.ner import NERProcessor
    from turkicnlp.processors.sentiment import SentimentProcessor
    from turkicnlp.processors.embeddings import NLLBEmbeddingsProcessor
    from turkicnlp.processors.translate import NLLBTranslateProcessor
    from turkicnlp.processors.stanza_backend import (
        StanzaTokenizer,
        StanzaMWTExpander,
        StanzaPOSTagger,
        StanzaLemmatizer,
        StanzaDepParser,
        StanzaNERProcessor,
    )
    ProcessorRegistry.register("tokenize", "rule", RegexTokenizer)
    ProcessorRegistry.register("tokenize", "rule_arabic", ArabicScriptTokenizer)
    ProcessorRegistry.register("tokenize", "neural", NeuralTokenizer)
    ProcessorRegistry.register("tokenize", "stanza", StanzaTokenizer)
    ProcessorRegistry.register("mwt", "neural", MWTProcessor)
    ProcessorRegistry.register("mwt", "stanza", StanzaMWTExpander)
    ProcessorRegistry.register("morph", "apertium", ApertiumMorphProcessor)
    ProcessorRegistry.register("morph", "neural", NeuralMorphProcessor)
    ProcessorRegistry.register("pos", "neural", NeuralPOSTagger)
    ProcessorRegistry.register("pos", "stanza", StanzaPOSTagger)
    ProcessorRegistry.register("lemma", "dictionary", DictionaryLemmatizer)
    ProcessorRegistry.register("lemma", "neural", NeuralLemmatizer)
    ProcessorRegistry.register("lexicon", "turkiclex", LexiconProcessor)
    ProcessorRegistry.register("lemma", "stanza", StanzaLemmatizer)
    ProcessorRegistry.register("depparse", "neural", BiaffineDepParser)
    ProcessorRegistry.register("depparse", "stanza", StanzaDepParser)
    ProcessorRegistry.register("ner", "stanza", StanzaNERProcessor)
    ProcessorRegistry.register("ner", "neural", NERProcessor)
    ProcessorRegistry.register("sentiment", "neural", SentimentProcessor)

    # Multilingual Glot500 backend (requires torch + transformers)
    try:
        from turkicnlp.processors.multilingual_backend import (
            MultilingualPOSTagger,
            MultilingualDepParser,
        )
        ProcessorRegistry.register("pos", "multilingual_glot500_model", MultilingualPOSTagger)
        ProcessorRegistry.register("depparse", "multilingual_glot500_model", MultilingualDepParser)
    except ImportError:
        pass  # torch/transformers not installed; multilingual backend unavailable

    # Multilingual Glot500 morph analyzer backend (requires torch + transformers)
    try:
        from turkicnlp.processors.multilingual_morph_backend import (
            MultilingualMorphAnalyzer,
            MultilingualMorphFeats,
            MultilingualMorphLemmatizer,
        )
        ProcessorRegistry.register("morph_neural", "multilingual_glot500_morph", MultilingualMorphAnalyzer)
        ProcessorRegistry.register("feats", "multilingual_glot500_morph", MultilingualMorphFeats)
        ProcessorRegistry.register("lemma", "multilingual_glot500_morph", MultilingualMorphLemmatizer)
    except ImportError:
        pass  # torch/transformers not installed; multilingual morph backend unavailable
    ProcessorRegistry.register("embeddings", "nllb", NLLBEmbeddingsProcessor)
    ProcessorRegistry.register("translate", "nllb", NLLBTranslateProcessor)

    # LLM backends (OpenAI-compatible API or local Hugging Face model)
    from turkicnlp.processors.llm_backend import (
        ApertiumLLMMorphProcessor,
        LLMMorphAnalyzer,
        LLMNERProcessor,
        LLMSentimentProcessor,
        LLMSpellcheckProcessor,
        LLMTranslateProcessor,
    )
    ProcessorRegistry.register("morph", "llm", LLMMorphAnalyzer)
    ProcessorRegistry.register("morph", "apertium_llm", ApertiumLLMMorphProcessor)
    ProcessorRegistry.register("ner", "llm", LLMNERProcessor)
    ProcessorRegistry.register("translate", "llm", LLMTranslateProcessor)
    ProcessorRegistry.register("sentiment", "llm", LLMSentimentProcessor)
    ProcessorRegistry.register("spellcheck", "llm", LLMSpellcheckProcessor)

    # Morpheme-aware SentencePiece tokenizer (sentencepiece imported on load)
    from turkicnlp.processors.sp_tokenizer import MorphemeAwareSPTokenizer
    ProcessorRegistry.register("sp_tokenize", "sentencepiece", MorphemeAwareSPTokenizer)


_register_builtins()

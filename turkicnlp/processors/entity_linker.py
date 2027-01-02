"""Entity linking (``nel``): which Wikidata entity does a name mean?"""

from __future__ import annotations

import threading
from typing import ClassVar, Optional

from turkicnlp.entities.linker import EntityLinker
from turkicnlp.models.document import Document
from turkicnlp.processors.base import Processor

# Types of the other NER backends (Stanza: Starlang for Turkish, KazNERD for Kazakh; LLM labels).
# Peoples, languages, offices, dates and amounts are not linked.
_TYPES = {
    "PER": "PER", "PERSON": "PER",
    "LOC": "LOC", "LOCATION": "LOC", "GPE": "LOC", "FACILITY": "LOC", "FAC": "LOC",
    "ORG": "ORG", "ORGANISATION": "ORG", "ORGANIZATION": "ORG",
    "EVENT": "EVENT",
    "MISC": "MISC", "ART": "MISC", "WORK_OF_ART": "MISC", "PRODUCT": "MISC", "PROJECT": "MISC",
    "LAW": "MISC",
}


class _Linkers:
    """Opens every knowledge base once; all languages share it."""

    _linkers: ClassVar[dict[str, EntityLinker]] = {}
    _lock: ClassVar[threading.RLock] = threading.RLock()

    @classmethod
    def get(cls, folder: Optional[str]) -> EntityLinker:
        from turkicnlp.entities.files import ensure_archive

        path = str(ensure_archive("nel", folder))
        with cls._lock:
            if path not in cls._linkers:
                cls._linkers[path] = EntityLinker(path)
            return cls._linkers[path]


class EntityLinkingProcessor(Processor):
    """Gives the entities of the ``ner`` processor their Wikidata number.

    Sets ``wikidata``, ``name``, ``description`` and ``score`` of every entity that the knowledge
    base knows; the others keep ``None``. The same person or place has the same number in every
    spelling, script and language. Option: ``nel_model`` (folder with files of your own).
    """

    NAME = "nel"
    PROVIDES = ["nel"]
    REQUIRES = ["tokenize", "ner"]
    LICENSE = "CC-BY-SA-4.0"
    LICENSE_NOTE = "Knowledge base from TurkicLex, downloaded separately; not bundled with library"

    def load(self, model_path: str = "") -> None:
        folder = self.config.get("model") or model_path or None
        self._linker = _Linkers.get(str(folder) if folder else None)
        self._loaded = True

    def process(self, doc: Document) -> Document:
        self.check_requirements(doc)
        text, known = doc.text, [e for e in doc.entities if e.type in _TYPES]
        places = [(e.start_char, e.end_char) for e in known]
        if known and doc._original_text and all(e._source for e in known):
            # The names were found in the input, not in the transliterated text.
            text, places = doc._original_text, [e._source for e in known]
        linked = self._linker.link(
            text, self.lang, [(*p, _TYPES[e.type]) for p, e in zip(places, known)]
        ) if known else {}
        hits = {id(e): linked.get(p) for p, e in zip(places, known)}
        for e in doc.entities:
            hit = hits.get(id(e))
            e.wikidata = hit.wikidata if hit else None
            e.name = hit.name if hit else None
            e.description = hit.description if hit else None
            e.score = hit.score if hit else None
        doc._processor_log.append("nel:wikidata")
        return doc

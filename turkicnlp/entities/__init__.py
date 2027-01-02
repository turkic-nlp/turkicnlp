"""Named entities in 21 Turkic languages: shared model files, name look-up and linking to Wikidata.

Most users need only the processors ``ner`` and ``nel`` of :class:`turkicnlp.Pipeline`.
:class:`EntityLinker` gives direct access to the knowledge base:

>>> from turkicnlp.entities import EntityLinker
>>> EntityLinker().lookup("Тоқаевтың", "kaz")[0].wikidata       # doctest: +SKIP
'Q200881'
"""

from turkicnlp.entities.files import ENTITY_LANGUAGES, ensure_archive
from turkicnlp.entities.linker import EntityLinker, LinkedEntity

__all__ = ["ENTITY_LANGUAGES", "EntityLinker", "LinkedEntity", "ensure_archive"]

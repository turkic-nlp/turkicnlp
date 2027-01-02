"""Named entity recognition with mmBERT: one model for 21 Turkic languages.

The model was trained on news articles in their original scripts, in the Common Turkic Alphabet
and, for Turkmen, Uzbek and Uyghur, in Cyrillic (https://github.com/turkic-nlp/media-analytics,
``ner_linker/``). Types: ``PER``, ``LOC``, ``ORG``, ``EVENT``, ``MISC``.

It reads the text itself, not the tokens of the toolkit: the results do not depend on the tokenizer.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Iterable, Optional

from turkicnlp.entities.files import ensure_archive
from turkicnlp.models.document import Document, Sentence, Span, Word
from turkicnlp.processors.base import Processor

if TYPE_CHECKING:           # torch takes seconds to import: only when the model is used
    import torch

_APOSTROPHES = "'’‘ʻʼ`´′"
_WORD = re.compile(rf"[^\W_]+(?:[{_APOSTROPHES}][^\W_]+)*")
_SENTENCE_END = re.compile(r"[.!?…؟۔][»”\"')\]]*\s|\n")
_CHUNK = re.compile(r"\S+")
#: Languages whose input is read as it is, also if the pipeline transliterates it for its other
#: models: Uyghur in the Common Turkic Alphabet is read better than in Arabic script (F1 87 and 81).
READ_INPUT: frozenset[str] = frozenset({"uig"})
#: Longest part of a text in word pieces, as in training.
MAX_PIECES = 256

# A part of a text: word pieces, and (piece, word) for the first piece of every word.
_Window = tuple[list[int], list[tuple[int, int]]]


def _windows(
    encoding: Any, text: str, words: list[tuple[int, int]], max_pieces: int = MAX_PIECES
) -> list[_Window]:
    """Divide a text of any length into parts of at most ``max_pieces`` word pieces.

    mmBERT needs 3 to 6 pieces for a word of many of these languages. A part ends with a sentence
    if one ends in its second half, else before a word in small letters, so that names stay whole.
    """
    ids, special, offsets = encoding.ids, encoding.special_tokens_mask, encoding.offsets
    n = len(ids)
    a = next((i for i in range(n) if not special[i]), n)
    b = next((i for i in range(n, a, -1) if not special[i - 1]), a)
    before, after = ids[:a], ids[b:]
    first: list[tuple[int, int]] = []
    k = 0
    for i in range(a, b):
        s, e = offsets[i]
        if e <= s:
            continue
        while k < len(words) and words[k][1] <= s:
            k += 1
        # A piece may start with the space before the word, or hold two words ("a.b").
        while k < len(words) and e > words[k][0]:
            first.append((i, k))
            k += 1
    starts: list[tuple[int, int]] = []          # (piece, word) where a part may begin
    for i, k in first:
        if not starts or starts[-1][0] != i:
            starts.append((i, k))
    out, at, room = [], a, max_pieces - len(before) - len(after)
    while at < b:
        end = min(at + room, b)
        if end < b:
            can = [(i, k) for i, k in starts if at + room // 2 <= i <= end and k]
            sentence = [
                i for i, k in can
                if _SENTENCE_END.search(text, max(words[k - 1][1] - 1, 0), words[k][0])
                and words[k - 1][1] - words[k - 1][0] > 2
            ]
            small = [i for i, k in can if text[words[k][0]].islower()]
            end = (sentence or small or [i for i, _ in can] or [end])[-1]
        pairs = [(i - at + len(before), k) for i, k in first if at <= i < end]
        out.append((before + ids[at:end] + after, pairs))
        at = end
    return out


def _decode(words: list[tuple[int, int]], tags: list[str]) -> list[tuple[int, int, str]]:
    """``(start, end, type)`` from one BIO tag per word."""
    out: list[list] = []
    open_ = False
    for (s, e), tag in zip(words, tags):
        if tag == "O":
            open_ = False
        elif tag[0] == "I" and open_ and out[-1][2] == tag[2:]:
            out[-1][1] = e
        else:
            out.append([s, e, tag[2:]])
            open_ = True
    return [(s, e, t) for s, e, t in out]


class NameModel:
    """The model and its tokenizer.

    Args:
        folder: Folder with ``config.json``, ``model.safetensors`` and ``tokenizer.json``.
        device: PyTorch device.
    """

    def __init__(self, folder: Path, device: torch.device) -> None:
        from tokenizers import Tokenizer
        from transformers import AutoModelForTokenClassification

        self.device = device
        # Not through transformers: version 4 can't read the tokenizer settings of version 5.
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        model = AutoModelForTokenClassification.from_pretrained(
            str(folder), attn_implementation="sdpa"
        )
        self._model = model.float().to(device).eval()
        self._labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        self._pad = model.config.pad_token_id or 0

    def find(self, texts: list[str], batch_size: int = 16) -> list[list[tuple[int, int, str]]]:
        """``(start, end, type)`` of the names in every text."""
        import torch

        words = [[m.span() for m in _WORD.finditer(t)] for t in texts]
        tags = [["O"] * len(w) for w in words]
        parts: list[tuple[int, _Window]] = []
        for i, text in enumerate(texts):
            if words[i]:
                parts += [(i, w) for w in _windows(self._tokenizer.encode(text), text, words[i])]
        parts.sort(key=lambda p: len(p[1][0]))          # little padding
        for at in range(0, len(parts), batch_size):
            batch = parts[at: at + batch_size]
            length = -(-max(len(w[0]) for _, w in batch) // 16) * 16
            ids = torch.full((len(batch), length), self._pad)
            mask = torch.zeros((len(batch), length), dtype=torch.long)
            for row, (_, (pieces, _first)) in enumerate(batch):
                ids[row, : len(pieces)] = torch.tensor(pieces)
                mask[row, : len(pieces)] = 1
            with torch.inference_mode():
                logits = self._model(
                    input_ids=ids.to(self.device), attention_mask=mask.to(self.device)
                ).logits
            for (i, (_, first)), best in zip(batch, logits.argmax(-1).tolist()):
                last = None
                for piece, k in first:
                    tag = self._labels[best[piece]]
                    if piece == last and tag[0] == "B":     # second word of one piece
                        tag = "I" + tag[1:]
                    tags[i][k] = tag
                    last = piece
        return [_decode(w, t) for w, t in zip(words, tags)]


class _NameModels:
    """Loads every model once; all languages share it."""

    _models: ClassVar[dict[tuple[str, str], NameModel]] = {}
    _lock: ClassVar[threading.RLock] = threading.RLock()

    @classmethod
    def get(cls, folder: Optional[str], use_gpu: bool) -> NameModel:
        from turkicnlp.processors.multilingual_backend import _resolve_device

        path, device = ensure_archive("ner", folder), _resolve_device(use_gpu)
        with cls._lock:
            at = (str(path), str(device))
            if at not in cls._models:
                cls._models[at] = NameModel(path, device)
            return cls._models[at]

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls._models.clear()


def attach_entities(doc: Document, found: Iterable[tuple[int, int, str]]) -> None:
    """Write names, given by their place in ``doc.text``, to the sentences and words.

    The place of an entity is exact. ``entity.words`` and ``word.ner`` follow the tokens, which can
    be larger: *Ankara-Bursa* is one token in some tokenizers. A name stays whole if the tokenizer
    ended a sentence inside it (*А. Жұманов*); it belongs to the sentence in which it begins.
    """
    placed: list[tuple[Word, Sentence]] = []
    for sent in doc.sentences:
        sent.entities = []
        for word in sent.words:
            word.ner = "O"
            if word.start_char is not None and word.end_char is not None:
                placed.append((word, sent))
    at = 0
    for start, end, type_ in sorted(found):
        while at < len(placed) and placed[at][0].end_char <= start:
            at += 1
        words = []
        for word, _ in placed[at:]:
            if word.start_char >= end:
                break
            words.append(word)
        if not words:
            continue
        placed[at][1].entities.append(Span(
            text=doc.text[start:end], type=type_, start_char=start, end_char=end, words=words
        ))
        for i, word in enumerate([w for w in words if w.ner == "O"]):
            word.ner = ("I-" if i else "B-") + type_


def project(
    source: str, target: str, spans: list[tuple[int, int, str]]
) -> Optional[list[tuple[int, int]]]:
    """Places in a transliterated text for places in the input.

    Every transliterator keeps the spaces, so the n-th chunk of both texts is the same one; inside
    a chunk the position is proportional. ``None`` if the numbers of chunks differ.
    """
    a = [m.span() for m in _CHUNK.finditer(source)]
    b = [m.span() for m in _CHUNK.finditer(target)]
    if len(a) != len(b):
        return None

    def move(at: int, is_end: bool) -> int:
        for (s, e), (x, y) in zip(a, b):
            if s <= at < e or is_end and at == e:
                return x + round((at - s) * (y - x) / (e - s))
        raise ValueError("a name can't begin or end at a space")

    return [(move(s, False), move(e, True)) for s, e, _ in spans]


class MmBertNERProcessor(Processor):
    """Finds people, places, organisations, events and other names in 21 Turkic languages.

    Options: ``ner_model`` (folder of a model of your own) and ``ner_batch_size`` (default 16).
    """

    NAME = "ner"
    PROVIDES = ["ner"]
    REQUIRES = ["tokenize"]
    LICENSE_NOTE = "Based on mmBERT (MIT); downloaded separately, not bundled with the library"

    def load(self, model_path: str = "") -> None:
        folder = self.config.get("model") or model_path or None
        self._names = _NameModels.get(
            str(folder) if folder else None, bool(self.config.get("use_gpu", False))
        )
        self._batch_size = int(self.config.get("batch_size", 16))
        self._loaded = True

    def process(self, doc: Document) -> Document:
        return self.process_batch([doc])[0]

    def process_batch(self, docs: list[Document]) -> list[Document]:
        """Several documents share the batches of the model, which is faster."""
        for doc in docs:
            self.check_requirements(doc)
        sources = [self._source(d) for d in docs]
        found = self._names.find(
            [d.text if s is None else s for d, s in zip(docs, sources)], self._batch_size
        )
        for doc, source, spans in zip(docs, sources, found):
            if source is None:
                attach_entities(doc, spans)
            else:
                self._attach_projected(doc, source, spans)
            doc._processor_log.append("ner:mmbert")
        return docs

    def _source(self, doc: Document) -> Optional[str]:
        """The input, if the pipeline transliterated it and the model reads it better."""
        source = doc._original_text
        if self.lang not in READ_INPUT or source is None or project(source, doc.text, []) is None:
            return None
        return source

    @staticmethod
    def _attach_projected(doc: Document, source: str, spans: list[tuple[int, int, str]]) -> None:
        """Attach names that were found in the input to the words of the transliterated text."""
        words = [w for w in doc.words if w.start_char is not None and w.end_char is not None]
        places, origin = [], {}
        for (start, end), (s, e, type_) in zip(project(source, doc.text, spans) or [], spans):
            # The position inside a chunk is not exact: take the words that are mostly inside.
            shared = [(min(end, w.end_char) - max(start, w.start_char), w) for w in words]
            inside = [w for n, w in shared if n > 0 and 2 * n >= w.end_char - w.start_char]
            if not inside:
                best = max(shared, key=lambda x: x[0], default=(0, None))
                if best[0] <= 0:
                    continue
                inside = [best[1]]
            place = inside[0].start_char, inside[-1].end_char
            if place not in origin:
                origin[place] = (s, e)
                places.append((*place, type_))
        attach_entities(doc, places)
        for entity in doc.entities:
            entity._source = origin.get((entity.start_char, entity.end_char))

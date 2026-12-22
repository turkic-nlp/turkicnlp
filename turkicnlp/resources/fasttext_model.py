"""Reader for fastText classification models (``.bin``), in plain Python and NumPy.

Language identification needs three things of a fastText model: the labels, the output
matrix and the vector of a text. The ``fasttext`` packages have no builds for current Python
versions, so the file is read directly. The matrices are mapped from the file and not loaded
into memory. The results are those of fastText's ``get_sentence_vector``.

File format and algorithm: https://github.com/facebookresearch/fastText (MIT licence),
``fasttext.cc``, ``dictionary.cc``. Quantized models (``.ftz``) are not supported.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

_MAGIC = 793712314
_VERSION = 12
_SUPERVISED = 3
_MASK32, _MASK64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF
_EOS = b"</s>"
_LABEL = b"__label__"
#: Bytes that end a word in fastText.
_SPACE = bytes.maketrans(b"\n\r\t\v\f\0", b"      ")


def _hash(data: bytes, h: int = 2166136261) -> int:
    """32-bit FNV-1a hash; fastText sign-extends bytes above 127."""
    for b in data:
        h = ((h ^ (b if b < 128 else b | 0xFFFFFF00)) * 16777619) & _MASK32
    return h


class FastTextModel:
    """A supervised fastText model.

    Args:
        path: Path of the ``.bin`` file.
    """

    def __init__(self, path: str | Path) -> None:
        with open(path, "rb") as f:
            magic, version = struct.unpack("<ii", f.read(8))
            if magic != _MAGIC or version > _VERSION:
                raise ValueError(f"Not a fastText model file: {path}")
            args = struct.unpack("<12i", f.read(48))
            f.read(8)
            self._word_ngrams, model, self._bucket, self._minn, self._maxn = args[5], args[7], args[8], args[9], args[10]
            if model != _SUPERVISED:
                raise ValueError(f"Not a fastText classification model: {path}")
            if version == 11:
                self._maxn = 0          # as in fastText: old supervised models have no character n-grams
            size, self._nwords, nlabels = struct.unpack("<3i", f.read(12))
            _tokens, pruned = struct.unpack("<qq", f.read(16))
            self._words: dict[bytes, int] = {}
            self._labels: list[str] = []
            self._read_entries(f, size)
            quantized = f.read(1) != b"\0"
            if quantized or pruned >= 0:
                raise ValueError(f"Quantized fastText models are not supported: {path}")
            self._input = self._matrix(f, path)
            if f.read(1) != b"\0":
                raise ValueError(f"Quantized fastText models are not supported: {path}")
            self._output = self._matrix(f, path)

    def _read_entries(self, f, size: int) -> None:
        # Each entry: the word, a zero byte, its count (8 bytes) and its type (1 byte).
        start, data, pos = f.tell(), f.read(1 << 24), 0
        for i in range(size):
            end = data.find(b"\0", pos)
            while end < 0 or end + 10 > len(data):
                more = f.read(1 << 24)
                if not more:
                    raise ValueError("Unexpected end of the fastText model file")
                start, data, pos = start + pos, data[pos:] + more, 0
                end = data.find(b"\0")
            word = data[pos:end]
            if data[end + 9]:
                self._labels.append(word.decode("utf-8", "replace"))
            else:
                self._words[word] = i
            pos = end + 10
        f.seek(start + pos)

    @staticmethod
    def _matrix(f, path) -> np.ndarray:
        rows, cols = struct.unpack("<qq", f.read(16))
        offset = f.tell()
        f.seek(rows * cols * 4, 1)
        return np.memmap(path, dtype="<f4", mode="r", offset=offset, shape=(rows, cols))

    def get_labels(self) -> list[str]:
        """All labels, in the order of the output matrix."""
        return list(self._labels)

    def get_output_matrix(self) -> np.ndarray:
        """One row per label, in memory."""
        return np.array(self._output)

    def _subwords(self, token: bytes) -> list[int]:
        """Rows of the character n-grams of ``<token>``."""
        if self._maxn <= 0 or self._bucket <= 0:
            return []
        word = b"<" + token + b">"
        # Start of every character; bytes 10xxxxxx continue one.
        starts = [i for i, b in enumerate(word) if b & 0xC0 != 0x80] + [len(word)]
        n_chars, rows = len(starts) - 1, []
        for i in range(n_chars):
            h = 2166136261
            for n in range(1, min(self._maxn, n_chars - i) + 1):
                h = _hash(word[starts[i + n - 1]: starts[i + n]], h)
                if n >= self._minn and not (n == 1 and (i == 0 or i + n == n_chars)):
                    rows.append(self._nwords + h % self._bucket)
        return rows

    def _rows(self, text: str) -> list[int]:
        """Rows of the input matrix that make up a line of text."""
        rows, hashes = [], []
        for token in [*text.encode("utf-8").translate(_SPACE).split(), _EOS]:
            index = self._words.get(token)
            if index is None and token.startswith(_LABEL):
                continue
            if index is not None:
                rows.append(index)
            if token != _EOS:
                rows += self._subwords(token)
            h = _hash(token)
            hashes.append(h if h < 1 << 31 else h - (1 << 32))
            if token == _EOS:
                break
        for i, h in enumerate(hashes):
            for other in hashes[i + 1: i + self._word_ngrams]:
                h = (h * 116049371 + other) & _MASK64
                rows.append(self._nwords + h % self._bucket)
        return rows

    def get_sentence_vector(self, text: str) -> np.ndarray:
        """Vector of one line of text: the mean of its words and n-grams."""
        if "\n" in text:
            raise ValueError("The text must be a single line")
        rows = self._rows(text)
        if not rows:
            return np.zeros(self._input.shape[1], dtype=np.float32)
        return np.asarray(self._input[rows]).mean(axis=0, dtype=np.float64).astype(np.float32)

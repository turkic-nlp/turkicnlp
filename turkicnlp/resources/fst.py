"""Loading of compiled Apertium transducers (``.hfst`` files in optimized-lookup format)."""

from __future__ import annotations

from pathlib import Path

_PRIVATE = 0xF0000       # first private-use character of plane 15


class Transducer:
    """Look-up in a compiled transducer, via `pyhfst <https://github.com/Rootroo-ltd/pyhfst>`_.

    The text is split into the symbols of the transducer here, because ``pyhfst`` (1.4) differs
    from the HFST tools in two cases: it takes a letter outside the alphabet for the end of the
    word (*Boş* is analysed as *Bo* by the Kazakh transducer), and it doesn't find a symbol that
    begins like a longer one (``<v>`` next to ``<vaux>``, if ``<v>`` is spelled out).
    """

    def __init__(self, path: str | Path) -> None:
        try:
            import pyhfst
        except ImportError as exc:
            raise ImportError(
                "The 'pyhfst' package is required for Apertium morphological analysis. "
                "Install it with: pip install pyhfst"
            ) from exc
        self._fst = pyhfst.HfstInputStream(str(path), cache=False).read()
        # A tree of letters; the key None holds the number of the symbol that ends there.
        self._symbols: dict = self._fst.tr.symbol_map
        # pyhfst gets one private-use character per symbol instead of the text.
        numbers: list[int] = []
        nodes = [self._symbols]
        while nodes:
            for key, value in nodes.pop().items():
                if key is None:
                    numbers.append(value)
                else:
                    nodes.append(value)
        self._fst.tr.symbol_map = {chr(_PRIVATE + n): {None: n} for n in numbers}

    def _encode(self, text: str) -> str | None:
        """The symbols of *text*, the longest ones first; ``None`` if a part is no symbol."""
        out, i = [], 0
        while i < len(text):
            node, end, number = self._symbols, 0, 0
            for j in range(i, len(text)):
                node = node.get(text[j])
                if node is None:
                    break
                if None in node:
                    end, number = j + 1, node[None]
            if not end:
                return None
            out.append(chr(_PRIVATE + number))
            i = end
        return "".join(out)

    def lookup(self, text: str) -> tuple[tuple[str, float], ...]:
        """``(output, weight)`` pairs, the lowest weight first, of a word (or ``lemma<tag>...`` for a generator)."""
        encoded = self._encode(text)
        if not encoded:
            return ()
        results = {(out, weight) for out, weight in self._fst.lookup(encoded)}
        # Same order as the HFST tools: the choice between equal readings depends on it.
        return tuple(sorted(results, key=lambda r: (r[1], r[0])))

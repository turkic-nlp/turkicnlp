"""Which Wikidata entity does a name mean? Look-up in the knowledge base and a trained decision.

The knowledge base holds the 3.3 million named entities of TurkicLex. For every name it gives
candidates; gradient-boosted trees judge each one by how the name was found, how well known the
entity is, whether type and country fit, and what the same name meant in the annotated news
articles. If no candidate is likely enough, the name stays without a link.

Trained in https://github.com/turkic-nlp/media-analytics (``ner_linker/``). The features must be
computed exactly as there.
"""

from __future__ import annotations

import collections
import json
import math
import re
import sqlite3
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np

from turkicnlp.entities.files import ensure_archive
from turkicnlp.entities.names import KEY_VERSION, key, key_hash, stems

#: Types of names, in the order of the features.
TYPES = ("PER", "LOC", "ORG", "EVENT", "MISC")

# Languages in which the knowledge base has a name, one bit each.
_BITS = {lang: 1 << i for i, lang in enumerate((
    "eng", "rus", "mul", "tur", "aze", "azb", "kaz", "kir", "uzb", "tat", "bak", "tuk", "kaa",
    "uig", "crh", "chv", "sah", "tyv", "krc", "kum", "nog", "alt", "kjh", "gag", "ota",
))}
_TURKIC = ~(_BITS["eng"] | _BITS["rus"] | _BITS["mul"])
_NEAR = {
    "azb": "aze", "aze": "azb", "bak": "tat", "tat": "bak", "krc": "kum", "kum": "nog",
    "nog": "kum", "crh": "tur", "gag": "tur", "kaa": "kaz",
}
# Words of a description that show the country where the news of a language are written.
_COUNTRY = {
    "alt": "russia altai", "aze": "azerbaijan", "bak": "bashk russia", "chv": "chuvash russia",
    "crh": "crimea ukrain russia", "gag": "moldov gagauz", "krc": "russia karach balkar",
    "kaa": "uzbek karakalpak", "kaz": "kazakh", "kjh": "khakas russia", "kum": "dagestan russia",
    "kir": "kyrgyz", "nog": "dagestan russia", "sah": "sakha yakut russia",
    "azb": "iran azerbaijan", "tat": "tatar russia", "tur": "turkish turkey türkiye",
    "tuk": "turkmen", "tyv": "tuva russia", "uig": "uyghur xinjiang china chinese", "uzb": "uzbek",
}
_ENDING_AFTER_APOSTROPHE = re.compile(r"[’'‘ʻʼ`´′](?=\w{1,8}$)")
_PAST = re.compile(
    r"\b(?:former|historical|ancient|medieval|18\d\d|1[0-7]\d\d|19\d\d\s?[-–]\s?(?:19|20)\d\d"
    r"|extinct|defunct|ottoman|soviet)\b|\(\d{3,4}\s?[-–]\s?\d{3,4}\)", re.I)
_AREA = re.compile(
    r"\b(?:Province|Region|Oblast|Krai|District|district|Governorate|Prefecture|County|Raion"
    r"|Municipality|Republic|Okrug)\b")
# The same in the texts, as keys: il, ilçe, oblus, rayon, viloyat, tuman, welaýat, улус, аймак ...
_AREA_IN_TEXT = re.compile(
    r"(?:^| )(?:ili?|il(?:in)?(?:in|de|den|e|i)|ilce\w*|(?:oblus|oblis|oblas|raon|region|regin"
    r"|audan|vil[ao]at|vilait|velaat|tuman|etra[bp]|ulus|ulu[hg]|koju|ayma[kg]|kra[yie]|olke|olki"
    r"|respublik|jumhuri|jomhuri|ealet|ostan|bolge|okrug|valili|nahi)\w*)$")
_LONG_WORD = re.compile(r"[^\W\d_]{3,}")


@dataclass(frozen=True)
class Candidate:
    """An entity that a name can mean, and how it was found."""

    qid: int
    name: str
    type: str           # from the description; OTHER = not clear
    descr: str
    names: int          # how many names it has in TurkicLex
    langs: int          # in how many Turkic languages
    own: int            # 2 = the name is known in the language of the text, 1 = in a close one
    off: int            # letters of endings taken off
    how: str            # text, short (last word left out) or seen (in the annotated articles)


@dataclass(frozen=True)
class LinkedEntity:
    """An entity of the knowledge base.

    Attributes:
        wikidata: Wikidata number, e.g. ``Q200881``.
        name: Its English name, or another one if there is none.
        description: Short description from Wikidata, can be empty.
        type: ``PER``, ``LOC``, ``ORG``, ``EVENT``, ``MISC`` or ``OTHER``, from the description.
        score: Probability that the name means this entity; ``None`` for plain look-ups.
    """

    wikidata: str
    name: str
    description: str
    type: str
    score: Optional[float] = None

    @property
    def url(self) -> str:
        """Page of the entity on Wikidata."""
        return f"https://www.wikidata.org/wiki/{self.wikidata}"


@dataclass
class NameGroup:
    """The places of one text that show one name: *Тоқаевтың*, *Тоқаев*, *Қасым-Жомарт Тоқаев*."""

    type: str
    forms: list[str]                    # the fullest form first
    spans: list[tuple[int, int]]


def _rule(c: Candidate, type_: str) -> float:
    """Simple order: known well, spelled like this in the language, little taken off, right type."""
    fits = 0.0 if c.type == type_ else -1.0 if c.type == "OTHER" else -2.5
    return math.log(1 + c.names) + .15 * c.langs + .7 * c.own - .35 * c.off + fits


def _general(name: str) -> bool:
    """"parliament", "west": a general word. "iPhone", "kun.uz" and Arabic letters are names."""
    return bool(name) and name == name.lower() and name != name.upper() and "." not in name


def _forms(text: str, lang: str) -> list[str]:
    """The name as it is and, first, without an ending after an apostrophe: *Ankara'ya*."""
    out = [text]
    m = _ENDING_AFTER_APOSTROPHE.search(text)
    uzbek_letter = m and lang in ("uzb", "kaa") and text[m.start() - 1] in "oOgG"
    if m and m.start() > 1 and not uzbek_letter:
        out.insert(0, text[: m.start()])
    return out


def surroundings(text: str, lang: str) -> set[str]:
    """Keys of the capitalised words of a text (all words in Arabic script), with their stems."""
    out = set()
    for word in _LONG_WORD.findall(text):
        if word[0].isupper() or word[0].lower() == word[0].upper():
            out.update(k for k, _ in stems(key(word, lang), 4))
    return out


def group_names(text: str, lang: str, spans: Iterable[tuple[int, int, str]]) -> list[NameGroup]:
    """Join the places of one text that show the same name, also a surname with the full name."""
    groups: list[NameGroup] = []
    keys: dict[int, set[str]] = {}
    stemmed: dict[int, set[str]] = {}
    for start, end, type_ in sorted(spans):
        form = text[start:end]
        k = key(form, lang)
        if not k:
            continue
        st = {x for x, _ in stems(k)}
        for g in groups:
            if g.type == type_ and (k in stemmed[id(g)] or keys[id(g)] & st):
                break
        else:
            g = NameGroup(type_, [], [])
            groups.append(g)
            keys[id(g)], stemmed[id(g)] = set(), set()
        keys[id(g)].add(k)
        stemmed[id(g)] |= st
        g.spans.append((start, end))
        if form not in g.forms:
            g.forms.append(form)

    def part_of(short: NameGroup, full: NameGroup) -> bool:
        ks, st = keys[id(short)], stemmed[id(short)]
        return any(
            " " in k and (set(k.split()) & st or {x for x, _ in stems(k.split()[-1])} & ks)
            for k in keys[id(full)]
        )

    for g in [g for g in groups if g.type == "PER" and all(" " not in k for k in keys[id(g)])]:
        full = [f for f in groups if f is not g and f.type == "PER" and part_of(g, f)]
        if len(full) == 1:
            full[0].forms += [x for x in g.forms if x not in full[0].forms]
            full[0].spans = sorted(full[0].spans + g.spans)
            groups.remove(g)
    for g in groups:
        g.forms.sort(key=lambda f: (-len(key(f, lang).split()), len(f)))
    return groups


class EntityLinker:
    """Links names to Wikidata, and looks names up in the knowledge base.

    Args:
        folder: Folder with ``kb.sqlite``, ``linker.npz`` and ``linker.json``. By default the
            released files are used and downloaded if they are missing (197 MB).
    """

    def __init__(self, folder: Optional[Union[str, Path]] = None) -> None:
        path = ensure_archive("nel", str(folder) if folder else None)
        info = json.loads((path / "linker.json").read_text(encoding="utf-8"))
        if info["key_version"] != KEY_VERSION:
            raise ValueError(
                f"{path} belongs to another version of TurkicNLP (key version "
                f"{info['key_version']}, this library has {KEY_VERSION})."
            )
        self.version: str = info["version"]
        self.languages: list[str] = info["languages"]
        self._threshold = float(info["threshold"])
        self._strict = {t: float(x) for t, x in info["strict"].items()}
        self._same = {int(a): int(b) for a, b in info["same"].items()}
        self._baseline, self._depth = float(info["baseline"]), int(info["depth"])
        with np.load(path / "linker.npz", allow_pickle=False) as data:
            self._trees = {
                k: data[k] for k in ("feature", "threshold", "left", "right", "value", "roots")
            }
            lines = data["meant_names"].tobytes().decode().split("\n")
            names = [tuple(x.split("\t")) for x in lines]
            self._meant: dict[tuple[str, ...], dict[int, int]] = {}
            for i, qid, n in data["meant"].tolist():
                self._meant.setdefault(names[i], {})[qid] = n
            self._seen = dict(data["seen"].tolist())
        uri = (path / "kb.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
        self._db = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._lock = threading.RLock()
        self._cache: dict[str, list[tuple[int, int]]] = {}

    # ------------------------------------------------------------------ knowledge base

    def _find(self, k: str) -> list[tuple[int, int]]:
        """``(entity, languages)`` of the entities with exactly this key."""
        if k not in self._cache:
            if len(self._cache) > 200_000:
                self._cache.clear()
            with self._lock:
                self._cache[k] = self._db.execute(
                    "SELECT qid, langs FROM name WHERE h=?", (key_hash(k),)
                ).fetchall()
        return self._cache[k]

    def _entities(self, qids: list[int]) -> list[tuple]:
        rows: list[tuple] = []
        for i in range(0, len(qids), 500):
            part = qids[i: i + 500]
            marks = ",".join("?" * len(part))
            with self._lock:
                rows += self._db.execute(
                    "SELECT qid, name, type, descr, names, langs FROM entity "
                    f"WHERE qid IN ({marks})", part
                ).fetchall()
        return rows

    def _search(self, text: str, lang: str, most: int = 30) -> list[Candidate]:
        """Entities with this name or a form that it can come from."""
        own_bit = _BITS.get(lang, 0)
        near_bits = own_bit | _BITS.get(_NEAR.get(lang, ""), 0)
        got: dict[int, tuple[int, int]] = {}             # entity -> letters taken off, own
        for form in _forms(text, lang):
            found = 0
            for k, off in stems(key(form, lang)):
                hits = self._find(k) if k else []
                for qid, bits in hits:
                    own = 2 if bits & own_bit else 1 if bits & near_bits else 0
                    if qid not in got or own > got[qid][1] and off <= got[qid][0]:
                        got[qid] = off, own
                found += bool(hits)
                if found == 3:          # the longest forms are enough
                    break
            if found and form != text:
                break
        out = [
            Candidate(
                q, name or "", t, d, n, (b & _TURKIC).bit_count(), got[q][1], got[q][0], "text"
            )
            for q, name, t, d, n, b in self._entities(list(got))
        ]
        # The right type is not known here, so it does not count.
        out.sort(key=lambda c: -_rule(c, c.type))
        return out[:most]

    def lookup(self, name: str, lang: str, limit: int = 5) -> list[LinkedEntity]:
        """Entities that a name can mean, the best known first, without any context.

        Args:
            name: A name in any script, also inflected.
            lang: ISO 639-3 code of its language.
            limit: At most so many.
        """
        found = [c for c in self._search(name, lang) if not _general(c.name)][:limit]
        return [LinkedEntity(f"Q{c.qid}", c.name, c.descr, c.type) for c in found]

    # ------------------------------------------------------------------ decision

    def _merge(self, c: Candidate) -> Candidate:
        """Entries that count as one, e.g. two for the same war."""
        if c.qid in self._same:
            for q, name, t, d, *_ in self._entities([self._same[c.qid]]):
                return replace(c, qid=q, name=name or "", type=t, descr=d)
        return c

    def _candidates(self, g: NameGroup, lang: str, keys: set[str]) -> list[Candidate]:
        found: dict[int, Candidate] = {}

        def look(forms: list[str], short: bool = False) -> None:
            for form in forms:
                for c in self._search(form, lang):
                    c = self._merge(c)
                    if not _general(c.name) and (
                        c.qid not in found or _rule(c, g.type) > _rule(found[c.qid], g.type)
                    ):
                        found[c.qid] = replace(c, how="short") if short else c

        look(g.forms[:4])
        if g.type in ("LOC", "ORG") and not any(c.own and c.off < 4 for c in found.values()):
            # "Нам улууһа": the name may be there without the word for village or district.
            look([f.rsplit(" ", 1)[0] for f in g.forms[:3] if " " in f], short=True)
        # What the name meant in the annotated articles, also if this spelling is not known.
        seen = [q for k in sorted(keys) for q in self._meant.get((lang, k), ()) if q not in found]
        for q, name, t, d, n, b in self._entities(list(dict.fromkeys(seen))):
            found[q] = Candidate(q, name or "", t, d, n, (b & _TURKIC).bit_count(), 2, 0, "seen")
        return sorted(found.values(), key=lambda c: (-_rule(c, g.type), c.qid))[:20]

    def _features(
        self, g: NameGroup, cand: list[Candidate], lang: str, keys: set[str], near: set[str]
    ) -> np.ndarray:
        """One row per candidate; the columns are listed in ``linker.json``."""
        first, best = g.forms[0], _rule(cand[0], g.type)
        meant: collections.Counter = collections.Counter()
        for k in keys:
            for q, n in self._meant.get((lang, k), {}).items():
                meant[q] = max(meant[q], n)
        total, n_words = sum(meant.values()), len(key(first, lang).split())
        places = _COUNTRY.get(lang, "").split()
        own_words = {w for k in keys for w in k.split()}
        # How many names of the description ("village in Keles, Bursa") the text mentions elsewhere.
        context = [
            len({
                k for k in (key(w, "eng") for w in _LONG_WORD.findall(c.descr) if w[0].isupper())
                if k in near and k not in own_words
            })
            for c in cand
        ]
        area = any(_AREA_IN_TEXT.search(k) for k in keys)
        rows = []
        for i, c in enumerate(cand):
            low, r = c.descr.lower(), _rule(c, g.type)
            rows.append([
                c.own, c.off, c.how == "seen", math.log(1 + c.names), c.langs, c.type == g.type,
                c.type == "OTHER", any(p in low for p in places), bool(_PAST.search(c.descr)),
                key(c.name, "eng") in keys, n_words, len(cand), i == 0, r, best - r,
                math.log(1 + self._seen.get(c.qid, 0)), math.log(1 + meant[c.qid]),
                meant[c.qid] / total if total else -1, len(g.forms) > 1 and n_words > 1,
                first.isupper() and len(first) < 8, len(first), c.how == "short",
                bool(_AREA.search(c.name)), area, context[i], context[i] - max(context),
                context[i] > 0, *(g.type == t for t in TYPES),
            ])
        return np.array(rows, dtype=np.float32)

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        """Walk all trees at the same time; a leaf leads to itself."""
        t, rows = self._trees, np.arange(len(x))[:, None]
        at = np.repeat(t["roots"][None, :], len(x), axis=0)
        for _ in range(self._depth):
            low = x[rows, t["feature"][at]] <= t["threshold"][at]
            at = np.where(low, t["left"][at], t["right"][at])
        return 1 / (1 + np.exp(-(self._baseline + t["value"][at].sum(axis=1))))

    def decide(self, g: NameGroup, lang: str, near: set[str]) -> Optional[LinkedEntity]:
        """The entity that a name means, or ``None``."""
        keys = {x for f in g.forms for x, _ in stems(key(f, lang))}
        cand = self._candidates(g, lang, keys)
        if not cand:
            return None
        p = self._probabilities(self._features(g, cand, lang, keys, near))
        i = int(p.argmax())
        if p[i] < max(self._threshold, self._strict.get(g.type, 0)):
            return None
        c = cand[i]
        return LinkedEntity(f"Q{c.qid}", c.name, c.descr, c.type, round(float(p[i]), 4))

    def link(
        self, text: str, lang: str, spans: Iterable[tuple[int, int, str]]
    ) -> dict[tuple[int, int], LinkedEntity]:
        """Link the names of one text.

        Args:
            text: The whole text; other names in it help to decide.
            lang: ISO 639-3 language code.
            spans: ``(start, end, type)`` of every name, with a type of :data:`TYPES`.

        Returns:
            ``(start, end)`` -> entity, for the names that have one.
        """
        groups = group_names(text, lang, spans)
        near = surroundings(text, lang) if groups else set()
        out = {}
        for g in groups:
            entity = self.decide(g, lang, near)
            if entity is not None:
                out.update((span, entity) for span in g.spans)
        return out

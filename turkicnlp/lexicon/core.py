"""The :class:`Lexicon`: read-only access to the TurkicLex files of one language.

Every language has up to three SQLite files, one per licence layer (``open``, ``gpl``,
``nc``). They are opened, not loaded: opening takes milliseconds whatever the size of the
language, and a look-up reads only the few database pages it needs.
"""

from __future__ import annotations

import logging
import math
import os
import sqlite3
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

from turkicnlp.lexicon.keys import KEY_VERSION, fold_key

logger = logging.getLogger(__name__)

LAYERS = ("open", "gpl", "nc")
LAYER_LICENSES = {"open": "CC-BY-SA-4.0", "gpl": "GPL-3.0-only", "nc": "CC-BY-NC-SA-4.0"}
#: Environment variable that switches the lexicon off in all processors (``0``, ``off`` or ``false``).
SWITCH = "TURKICNLP_LEXICON"
_CACHE_SIZE = 50_000
#: Kinds of readings that no source states.
GUESSES = frozenset({"corpus", "rule"})

# Languages of the translations that are not Turkic, by the code used in the files.
_PIVOTS = {"eng": "en", "rus": "ru", "deu": "de", "ger": "de", "fra": "fr", "fre": "fr"}


class LexiconNotInstalled(FileNotFoundError):
    """The lexicon files of a language are not on this computer."""


@dataclass(frozen=True)
class Translation:
    """A word of another language with the same meaning.

    ``status`` is ``attested`` (a dictionary, Wiktionary or a parallel corpus has the pair)
    or ``inferred`` (derived from other links of the graph). ``confidence`` is the share of
    links with the same kind of evidence that an independent resource confirms.
    """

    lang: str
    word: str
    status: str
    confidence: float
    n_sources: int


@dataclass(frozen=True)
class Form:
    """An inflected form or another spelling of an entry."""

    form: str
    feats: str
    tags: tuple[str, ...]


@dataclass(frozen=True)
class Sense:
    """One meaning: a gloss, a concept shared with other languages, or both."""

    gloss: Optional[str]
    definition: Optional[str]
    concept: Optional[str]
    wikidata: Optional[str]
    examples: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class Cognate:
    """A related word of the same origin."""

    lang: str
    form: str


@dataclass(frozen=True)
class Analysis:
    """A reading of a word: which entry it belongs to and how.

    ``kind`` is ``lemma`` (the word is the entry itself), ``spelling`` (another spelling of
    it), ``form`` (a listed inflected form), ``corpus`` (a corpus word that TurkicLex mapped
    to the entry with suffix rules) or ``rule`` (an unlisted word whose suffixes were taken
    off just now). The last two are guesses.
    """

    entry_id: int
    lemma: str
    upos: str
    feats: str
    kind: str
    score: float


class Entry:
    """A dictionary entry. Details are read from the files when they are asked for."""

    __slots__ = ("_lex", "id", "lang", "lemma", "upos", "cts", "layer", "n_sources", "frequency",
                 "spellings", "analysis", "__weakref__")

    def __init__(self, lex: "Lexicon", row: tuple, layer: str, analysis: Optional[Analysis] = None):
        self._lex = lex
        self.id, self.lemma, self.cts, self.upos, self.n_sources, self.frequency = row[:6]
        self.spellings: tuple[str, ...] = tuple(row[7].split("\t")) if row[7] else (self.lemma,)
        self.lang = lex.lang
        self.layer = layer
        #: How the word that was looked up belongs to this entry.
        self.analysis = analysis

    def translations(
        self,
        target: Union[str, Iterable[str], None] = None,
        inferred: bool = True,
        limit: Optional[int] = None,
    ) -> list[Translation]:
        """Translations, the best supported ones first.

        Args:
            target: Language code (``uzb``, ``eng``) or several; ``None`` for all languages.
            inferred: Also return translations that TurkicLex inferred.
            limit: At most this many per language.
        """
        return self._lex._translations(self.id, target, inferred, limit)

    @property
    def forms(self) -> list[Form]:
        """All listed forms with their grammatical features."""
        return self._lex._forms(self.id)

    @property
    def senses(self) -> list[Sense]:
        """Glosses and concepts."""
        return self._lex._senses(self.id)

    @property
    def cognates(self) -> list[Cognate]:
        """Words of the same origin in other languages (and Proto-Turkic, ``trk-pro``)."""
        return self._lex._cognates(self.id)

    @property
    def license(self) -> str:
        """Licence of the layer this entry comes from."""
        return LAYER_LICENSES[self.layer]

    def to_dict(self, max_forms: int = 50) -> dict:
        """Everything about the entry as plain Python data (e.g. for JSON)."""
        from dataclasses import asdict

        return {
            "lang": self.lang, "lemma": self.lemma, "upos": self.upos, "cts": self.cts,
            "spellings": list(self.spellings), "frequency": self.frequency, "n_sources": self.n_sources,
            "license": self.license,
            "translations": [asdict(t) for t in self.translations()],
            "senses": [asdict(s) for s in self.senses],
            "forms": [asdict(f) for f in self.forms[:max_forms]],
            "cognates": [asdict(c) for c in self.cognates],
        }

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Entry) and (self.lang, self.id) == (other.lang, other.id)

    def __hash__(self) -> int:
        return hash((self.lang, self.id))

    def __repr__(self) -> str:
        return f"<Entry {self.lemma} {self.upos} ({self.lang})>"


def _dir(lang: str) -> Path:
    from turkicnlp.resources.registry import ModelRegistry

    return ModelRegistry.default_dir() / lang / "lexicon"


def _files(lang: str, path: Optional[Path] = None) -> dict[str, Path]:
    base = Path(path) if path is not None else _dir(lang)
    return {y: f for y in LAYERS if (f := base / f"{lang}.lexicon.{y}.sqlite").exists()}


def lexicon_installed(lang: str) -> list[str]:
    """Installed licence layers of a language, e.g. ``["open", "nc"]``."""
    return list(_files(lang))


class Lexicon:
    """Look up words of one Turkic language in TurkicLex.

    Args:
        lang: ISO 639-3 code of a TurkicNLP language.
        layers: Licence layers to use: ``open`` (CC BY-SA 4.0), ``gpl`` (GPL-3.0), ``nc``
            (CC BY-NC-SA 4.0). Default: all layers that are installed; if none is, the open
            layer is downloaded.
        path: Folder with the files, instead of the model folder of TurkicNLP.
        download: Set to ``False`` to raise :class:`LexiconNotInstalled` instead of downloading.

    A ``Lexicon`` can be used from several threads.
    """

    def __init__(
        self,
        lang: str,
        layers: Optional[Iterable[str]] = None,
        path: Union[str, Path, None] = None,
        download: bool = True,
    ) -> None:
        self.lang = lang
        wanted = None if layers is None else ([layers] if isinstance(layers, str) else list(layers))
        for y in wanted or ():
            if y not in LAYERS:
                raise ValueError(f"Unknown layer '{y}'. Choose from {', '.join(LAYERS)}.")
        base = Path(path) if path is not None else None
        files = _files(lang, base)
        missing = [y for y in (wanted or (["open"] if not files else [])) if y not in files]
        if missing:
            if not download or base is not None:
                raise LexiconNotInstalled(
                    f"No {'/'.join(missing)} lexicon for '{lang}' in {base or _dir(lang)}. "
                    f"Run: turkicnlp.download('{lang}', processors=['lexicon'])"
                )
            from turkicnlp.resources.downloader import download_lexicon

            download_lexicon(lang, missing)
            files = _files(lang)
        self._paths = {y: files[y] for y in (wanted or files)}
        self._local = threading.local()
        self._cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._lock = threading.Lock()
        self._translit = None
        meta = self.info
        if int(meta.get("key_version", 0)) != KEY_VERSION:
            raise RuntimeError(
                f"The lexicon files of '{lang}' were made for another version of TurkicNLP. "
                f"Run: turkicnlp.download('{lang}', processors=['lexicon'], force=True)"
            )

    # ------------------------------------------------------------------ files

    @property
    def _dbs(self) -> list[tuple[str, sqlite3.Connection]]:
        dbs = getattr(self._local, "dbs", None)
        if dbs is None:
            dbs = []
            for layer, p in self._paths.items():
                # immutable: no locks and no journal files, also from a read-only folder
                con = sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
                con.execute("PRAGMA mmap_size=1073741824")
                con.execute("PRAGMA cache_size=-8000")
                dbs.append((layer, con))
            self._local.dbs = dbs
        return dbs

    def _all(self, sql: str, args: tuple = ()) -> list[tuple]:
        return [r for _, db in self._dbs for r in db.execute(sql, args)]

    @property
    def layers(self) -> list[str]:
        """Licence layers in use."""
        return list(self._paths)

    @property
    def info(self) -> dict[str, str]:
        """Release, language and number of entries per layer."""
        out: dict[str, str] = {}
        for layer, db in self._dbs:
            for k, v in db.execute("SELECT key, value FROM meta"):
                out[f"entries_{layer}" if k == "entries" else k] = v
        return out

    @property
    def license_info(self) -> dict[str, str]:
        """Licence of every layer in use."""
        return {y: LAYER_LICENSES[y] for y in self._paths}

    # ------------------------------------------------------------------ readings

    def _to_primary(self, word: str) -> Optional[str]:
        """The word in the language's primary script, if it is written in another one."""
        from turkicnlp.scripts import get_script_config
        from turkicnlp.scripts.detector import detect_script
        from turkicnlp.scripts.transliterator import Transliterator

        try:
            script, primary = detect_script(word), get_script_config(self.lang).primary
            if script is None or script == primary:
                return None
            return Transliterator(self.lang, script, primary).transliterate(word)
        except ValueError:
            return None

    def _readings(self, key: str) -> list[tuple]:
        """(entry row, layer, kind, feats) for a look-up key."""
        hits: dict[int, tuple[str, str]] = {}
        for entry, feats in self._all(
            "SELECT f.entry, t.feats FROM form f JOIN tagset t ON t.id = f.tags WHERE f.key = ?", (key,)
        ):
            if entry not in hits or len(feats) > len(hits[entry][1]):
                hits[entry] = ("form", feats)
        if not hits:
            for (entry,) in self._all("SELECT entry FROM corpus WHERE key = ?", (key,)):
                hits[entry] = ("corpus", "_")
        out = []
        for entry, (kind, feats) in hits.items():
            row = self._row(entry)
            if row is None:
                continue
            r = row[0]
            if r[6] == key:
                kind = "lemma"
            elif kind == "form" and feats == "_" and r[7] and any(
                fold_key(x, self.lang) == key for x in r[7].split("\t")
            ):
                kind = "spelling"
            elif r[3] in _INVARIABLE_ONSET and (r[6][:1] != key[:1] or len(r[6]) == 1):
                continue        # Turkic nominals only change at their end: an error of the source
            out.append((r, row[1], kind, feats))
        return out

    def _by_rule(self, key: str) -> list[tuple]:
        """Readings of a word that no file lists: suffixes off, stem in the lexicon."""
        from turkicnlp.lexicon.suffixes import candidates
        from turkicnlp.processors.lexicon import citation_forms

        out: dict[int, tuple] = {}
        for stem, kind, feats in candidates(key, self.lang):
            keys = [stem] + (citation_forms(stem, self.lang) if kind == "V" else [])
            for (entry,) in self._all(
                "SELECT entry FROM form WHERE key IN (%s)" % ",".join("?" * len(keys)), tuple(keys)
            ):
                r = None if entry in out else self._row(entry)
                if r is None or r[0][8]:
                    continue
                row = r[0]
                if kind == "N" and (row[3] not in _INFLECTED or row[6] != stem):
                    continue
                if kind == "V" and (row[3] not in _VERBAL or row[6] != stem and self._stem(row[1]) != stem):
                    continue
                out[entry] = (row, r[1], "rule", "|".join(f"{k}={v}" for k, v in sorted(feats.items())) or "_")
        return list(out.values())

    def _stem(self, lemma: str) -> str:
        from turkicnlp.processors.lexicon import verb_stem

        return fold_key(verb_stem(lemma, self.lang), self.lang)

    def _row(self, entry: int) -> Optional[tuple]:
        for layer, db in self._dbs:
            r = db.execute(
                "SELECT id, lemma, cts, upos, nsrc, freq, key, spellings, form_of FROM entry WHERE id = ?", (entry,)
            ).fetchone()
            if r is not None:
                return r, layer
        return None

    def _cached(self, word: str) -> list[tuple]:
        key = fold_key(word, self.lang)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        rows = self._readings(key) if key else []
        if not rows and key:
            other = self._to_primary(word)
            if other:
                rows = self._readings(fold_key(other, self.lang))
            rows = rows or (self._by_rule(key) if "'" not in key[:2] else [])
        with self._lock:
            self._cache[key] = rows
            if len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)
        return rows

    def analyze(self, word: str, upos: Optional[str] = None) -> list[Analysis]:
        """Readings of a word, the most likely one first.

        Args:
            word: A word as it stands in a text, in any script of the language.
            upos: Its part of speech, if known. It ranks the readings, it doesn't filter them.
        """
        out = []
        for row, _, kind, feats in self._cached(word):
            out.append(Analysis(row[0], row[1], row[3], feats, kind, _score(row, kind, word, upos, self.lang)))
        out.sort(key=lambda a: (-a.score, a.entry_id))
        return out

    # ------------------------------------------------------------------ public look-ups

    def lookup(self, word: str, upos: Optional[str] = None, limit: Optional[int] = None) -> list[Entry]:
        """Entries for a word or one of its inflected forms, the most likely one first.

        >>> Lexicon("kaz").lookup("кітаптарды")[0].lemma
        'кітап'
        """
        found = []
        for a in self.analyze(word, upos)[:limit]:
            row = self._row(a.entry_id)
            if row is not None:
                found.append(Entry(self, row[0], row[1], a))
        return found

    def lemmatize(self, word: str, upos: Optional[str] = None) -> Optional[str]:
        """Dictionary form of a word, or ``None`` if the word is not known."""
        a = self.analyze(word, upos)
        return a[0].lemma if a else None

    def is_word(self, word: str) -> bool:
        """Whether the word is an entry or a listed form (guesses don't count)."""
        return any(kind not in GUESSES for _, _, kind, _ in self._cached(word))

    def has_lemma(self, lemma: str, upos: Optional[str] = None) -> bool:
        """Whether there is an entry with this dictionary form (and part of speech)."""
        return any(
            kind == "lemma" and (upos is None or row[3] == upos or row[3] == "X")
            for row, _, kind, _ in self._cached(lemma)
        )

    def _lists_verb(self, stem: str) -> bool:
        """Whether a source lists this as a verb of its own (not as a form of another entry)."""
        return any(kind == "lemma" and row[3] in _VERBAL for row, _, kind, _ in self._cached(stem))

    def frequency(self, word: str) -> int:
        """How often the entry of this word, with all its forms, occurs in the TurkicLex corpora."""
        a = self._cached(word)
        return max((row[5] for row, _, _, _ in a), default=0)

    def translate(
        self, word: str, target: str, upos: Optional[str] = None, inferred: bool = True, limit: int = 10
    ) -> list[Translation]:
        """Translations of a word into another language.

        >>> [t.word for t in Lexicon("kaz").translate("су", "tur")][:1]
        ['su']
        """
        out: dict[str, Translation] = {}
        for a in self.analyze(word, upos):
            for t in self._translations(a.entry_id, target, inferred, None):
                out.setdefault(fold_key(t.word, t.lang), t)
        return list(out.values())[:limit]

    def search(self, prefix: str, limit: int = 20) -> list[Entry]:
        """Entries that begin with ``prefix``, the most frequent ones first."""
        key = fold_key(prefix, self.lang)
        if not key:
            return []
        rows = []
        for layer, db in self._dbs:
            rows += [(r, layer) for r in db.execute(
                "SELECT id, lemma, cts, upos, nsrc, freq, key, spellings, form_of FROM entry "
                "WHERE key >= ? AND key < ? ORDER BY freq DESC, nsrc DESC LIMIT ?",
                (key, key + "\U0010ffff", limit))]
        rows.sort(key=lambda x: (-x[0][5], -x[0][4], x[0][0]))
        return [Entry(self, r, y) for r, y in rows[:limit]]

    # ------------------------------------------------------------------ details of an entry

    def _translations(self, entry, target, inferred, limit) -> list[Translation]:
        sql = "SELECT lang, word, status, conf, nsrc FROM tr WHERE entry = ?"
        args: list = [entry]
        if target is not None:
            langs = [target] if isinstance(target, str) else list(target)
            langs = [_PIVOTS.get(x, x) for x in langs]
            sql += " AND lang IN (%s)" % ",".join("?" * len(langs))
            args += langs
        if not inferred:
            sql += " AND status = 0"
        best: dict[tuple[str, str], tuple] = {}
        for r in self._all(sql, tuple(args)):
            k = (r[0], r[1])
            if k not in best or (r[2], -r[4]) < (best[k][2], -best[k][4]):
                best[k] = r
        rows = sorted(best.values(), key=lambda r: (r[0], r[2], -r[4], -r[3], r[1]))
        out, per_lang = [], {}
        for lang, word, status, conf, n in rows:
            per_lang[lang] = per_lang.get(lang, 0) + 1
            if limit is None or per_lang[lang] <= limit:
                out.append(Translation(lang, word, "inferred" if status else "attested", conf, n))
        return out

    def _forms(self, entry) -> list[Form]:
        seen, out = set(), []
        for form, key, tags, feats in self._all(
            "SELECT f.form, f.key, t.tags, t.feats FROM form f JOIN tagset t ON t.id = f.tags WHERE f.entry = ?",
            (entry,),
        ):
            text = form or key
            if text not in seen:
                seen.add(text)
                out.append(Form(text, feats, tuple(tags.split("\t")) if tags else ()))
        return out

    def _senses(self, entry) -> list[Sense]:
        out, seen = [], set()
        for gloss, definition, ili, wd, ex, status in self._all(
            "SELECT s.gloss, c.definition, c.ili, c.wikidata, s.examples, s.status FROM sense s "
            "LEFT JOIN concept c ON c.id = s.concept WHERE s.entry = ? ORDER BY s.status, s.rowid", (entry,)
        ):
            k = (gloss, ili, wd)
            if k not in seen:
                seen.add(k)
                out.append(Sense(gloss, definition, ili, wd, tuple(ex.split("\t")) if ex else (),
                                 "inferred" if status else "attested"))
        return out

    def _cognates(self, entry) -> list[Cognate]:
        rows = self._all(
            "SELECT DISTINCT m.lang, m.form FROM cognate c JOIN cognate_member m ON m.set_id = c.set_id "
            "WHERE c.entry = ?", (entry,)
        )
        return [Cognate(x, f) for x, f in sorted(set(rows)) if x != self.lang]

    # ------------------------------------------------------------------

    def __contains__(self, word: str) -> bool:
        return self.is_word(word)

    def __len__(self) -> int:
        return sum(int(db.execute("SELECT value FROM meta WHERE key = 'entries'").fetchone()[0]) for _, db in self._dbs)

    def __repr__(self) -> str:
        return f"<Lexicon {self.lang}: {len(self):,} entries, layers {', '.join(self.layers)}>"


_INVARIABLE_ONSET = frozenset({"NOUN", "PROPN", "ADJ", "ADV"})
_NOMINAL = frozenset({"NOUN", "PROPN"})
_INFLECTED = frozenset({"NOUN", "PROPN", "ADJ", "PRON", "NUM", "X"})
_VERBAL = frozenset({"VERB", "AUX"})


W_PREFIX = 1.0


def _score(row: tuple, kind: str, word: str, upos: Optional[str], lang: str = "") -> float:
    """How likely a reading is. The weights were set on treebank words, see docs/lexicon.md."""
    entry_upos, n_sources, freq, form_of = row[3], row[4], row[5], row[8]
    s = {"lemma": 3.0, "spelling": 2.7, "form": 2.5, "corpus": 0.5, "rule": 0.0}[kind]
    if upos:
        if entry_upos == upos:
            s += 4.0
        elif {entry_upos, upos} <= _NOMINAL or {entry_upos, upos} <= _VERBAL:
            s += 2.0
        elif entry_upos == "X":
            s += 1.0
    if entry_upos == "X":
        s -= 1.0
    if entry_upos == "PROPN" and upos != "PROPN":
        s += 0.5 if word[:1].isupper() else -2.0
    # Turkic languages add suffixes: a lemma that shares the word's beginning is more likely.
    key = fold_key(word, lang)
    s += W_PREFIX * len(os.path.commonprefix([key, row[6]])) / max(1, len(row[6]))
    if form_of:                                     # an inflected form that a source lists as a word
        s -= 3.0
    return s + 0.6 * math.log10(1 + freq) + 0.3 * math.log2(max(n_sources, 1))


# ---------------------------------------------------------------------- for the processors

_shared: dict[tuple, Lexicon] = {}
_shared_lock = threading.Lock()


def find_lexicon(lang: str, setting: object = None, download: bool = False) -> Optional[Lexicon]:
    """The lexicon a processor should use, or ``None``.

    Args:
        lang: Language code.
        setting: The user's ``lexicon`` option: ``False`` for none, a :class:`Lexicon`, a
            layer name or list of layers, ``True``/``None`` for the installed layers.
        download: Download the open layer if nothing is installed. A failed download is
            logged and never stops the processor: the lexicon improves its output, but it
            works without.
    """
    if isinstance(setting, Lexicon):
        return setting
    if setting is False or (setting is None and os.environ.get(SWITCH, "").lower() in ("0", "off", "false")):
        return None
    layers = None if setting in (None, True) else ((setting,) if isinstance(setting, str) else tuple(setting))
    if not download and not lexicon_installed(lang):
        return None
    key = (lang, str(_dir(lang)), layers, tuple(lexicon_installed(lang)))
    with _shared_lock:
        if key in _shared:
            return _shared[key]
        try:
            lex = Lexicon(lang, layers=layers, download=download)
        except Exception as exc:  # noqa: BLE001 - optional resource
            logger.warning("Lexicon for '%s' not available, continuing without it: %s", lang, exc)
            return None
        _shared[(lang, str(_dir(lang)), layers, tuple(lexicon_installed(lang)))] = lex
        return lex

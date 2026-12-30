"""
Morphological analysis with Apertium transducers.

Provides :class:`ApertiumMorphProcessor` (reads the compiled transducers itself, no
system Apertium install needed).
"""

from __future__ import annotations

import json
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Optional

from turkicnlp.models.document import Document
from turkicnlp.processors.base import Processor
from turkicnlp.scripts import Script, get_script_config
from turkicnlp.scripts.transliterator import Transliterator, own_ng_letter


# Languages whose orthography separates suffixes of proper names with an
# apostrophe (Türkiye'de). In Uzbek or Karakalpak the apostrophe is part of
# letters (o‘, g‘) or marks a glottal stop, so it is not a suffix boundary.
APOSTROPHE_SUFFIX_LANGS = frozenset({"tur", "aze", "crh", "gag", "ota"})


class ApertiumMorphProcessor(Processor):
    """Morphological analyzer using Apertium FST data, loaded with ``pyhfst``.

    The compiled ``.hfst`` transducer is loaded via the ``pyhfst`` Python package.
    No system Apertium installation is required.

    License note:
        The ``.hfst`` data files are GPL-3.0 licensed and are downloaded
        separately from the Apache-2.0 turkicnlp library.
    """

    NAME = "morph"
    PROVIDES = ["lemma", "pos", "feats"]
    REQUIRES = ["tokenize"]
    LICENSE = "GPL-3.0"
    LICENSE_NOTE = "Apertium FST data downloaded separately; not bundled with library"
    _HYPHEN_CHARS = {"-", "‐", "‑", "‒", "–", "—", "―"}

    def __init__(
        self,
        lang: str,
        script: Optional[Script] = None,
        config: Optional[dict] = None,
    ) -> None:
        super().__init__(lang, script, config)
        self._analyzer = None       # resources.fst.Transducer
        self._generator = None      # resources.fst.Transducer (optional)
        self._tag_mapper = None
        self._to_fst_translit = None
        self._from_fst_translit = None
        self._script_config = None
        self._apertium_script = None
        self._needs_translit = False
        # Optional external Apertium tagger integration (command + args).
        self._tagger_cmd = self.config.get("apertium_tagger_cmd")
        self._tagger_args = self.config.get("apertium_tagger_args", [])
        # Closed-class lexicon: form_lower → [(upos, feats), ...]
        # Populated by load() from resources/lexicons/<lang>.json.
        self._lexicon: dict[str, list[tuple[str, str]]] = {}
        self._model_spelling = False
        try:
            self._script_config = get_script_config(lang)
            self._apertium_script = self._script_config.apertium_script
            if self.config.get("apertium_script"):
                self._apertium_script = Script(self.config["apertium_script"])
            self._needs_translit = (
                script is not None
                and self._apertium_script is not None
                and script != self._apertium_script
            )
        except ValueError:
            self._script_config = None
            self._apertium_script = None
            self._needs_translit = False

    def load(self, model_path: str | Path) -> None:
        """Load compiled HFST transducer from the downloaded data directory.

        Args:
            model_path: Path to the apertium data directory, e.g.
                ``~/.turkicnlp/models/kaz/Cyrl/morph/apertium/``.
        """
        model_path = Path(model_path)

        analyzer_path = self._select_fst_file(model_path, "automorf")
        if analyzer_path is None:
            raise FileNotFoundError(
                f"No .automorf.hfst file found in {model_path}. "
                f"Run: turkicnlp.download('{self.lang}') to download Apertium data."
            )

        from turkicnlp.resources.fst import Transducer

        self._analyzer = Transducer(analyzer_path)

        generator_path = self._select_fst_file(model_path, "autogen")
        if generator_path is not None:
            self._generator = Transducer(generator_path)

        from turkicnlp.resources.tag_mappings import load_tag_map

        self._tag_mapper = load_tag_map(self.lang)

        fst_script = self._apertium_script
        metadata_path = model_path / "metadata.json"
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata.get("script"):
                    fst_script = Script(metadata["script"])
            except json.JSONDecodeError:
                pass

        self._apertium_script = fst_script
        self._needs_translit = (
            self.script is not None and fst_script is not None and self.script != fst_script
        )
        self._to_fst_translit = None
        self._from_fst_translit = None
        if self._needs_translit:
            self._to_fst_translit = Transliterator(self.lang, self.script, fst_script)
            self._from_fst_translit = Transliterator(self.lang, fst_script, self.script)

        # Load closed-class lexicon for disambiguation and fallback.
        lexicon_path = (
            Path(__file__).resolve().parents[1] / "resources" / "lexicons" / f"{self.lang}.json"
        )
        self._lexicon = {}
        if lexicon_path.exists():
            try:
                data = json.loads(lexicon_path.read_text(encoding="utf-8"))
                for entry in data.get("entries", []):
                    upos = entry.get("upos", "")
                    feats = entry.get("feats", "_")
                    for form in entry.get("forms", []):
                        key = self._lower(form)
                        if key not in self._lexicon:
                            self._lexicon[key] = []
                        self._lexicon[key].append((upos, feats))
            except Exception:
                pass

        from turkicnlp.processors.lexicon import lexicon_of

        self._lex = lexicon_of(self)
        self._loaded = True

    def process(self, doc: Document) -> Document:
        """Run HFST morphological analysis on each word.

        Steps:
            1. Optionally transliterate to FST script
            2. Look up in HFST transducer
            3. Disambiguate (pick best reading)
            4. Map Apertium tags to UD tags
            5. Optionally transliterate lemma back
        """
        self.check_requirements(doc)
        if self._analyzer is None:
            raise RuntimeError(
                "ApertiumMorphProcessor is not loaded. "
                "Call load() with a valid model path first."
            )
        from turkicnlp.processors.lexicon import in_model_spelling

        self._model_spelling = in_model_spelling(doc)

        for sentence in doc.sentences:
            readings_by_word: list[Optional[list[dict]]] = []
            for idx, word in enumerate(sentence.words):
                if word.upos == "PUNCT" or self._is_punctuation_token(word.text):
                    word.lemma = word.text
                    word.upos = "PUNCT"
                    word.feats = "_"
                    readings_by_word.append(None)
                    continue

                surface = word.text
                if self._needs_translit and self._to_fst_translit:
                    surface = self._to_fst_translit.transliterate(surface)

                readings_by_word.append(self._word_readings(surface, sentence.words, idx))

            tagged_readings = self._tagger_disambiguate(sentence.words, readings_by_word)

            for idx, word in enumerate(sentence.words):
                readings = readings_by_word[idx]
                if readings is None:
                    continue

                if not readings:
                    fallback = self._fallback_for_unknown(
                        word.text,
                        sentence_words=sentence.words,
                        word_index=idx,
                    )
                    if fallback:
                        word.lemma = fallback["lemma"]
                        word.upos = fallback["upos"]
                        word.feats = fallback["feats"]
                    else:
                        word.lemma = word.text
                        if word.upos is None:
                            word.upos = "X"
                        if word.feats is None:
                            word.feats = "_"
                    continue

                best = None
                if tagged_readings is not None:
                    best = tagged_readings[idx]

                if best is None:
                    best = self._disambiguate(
                        readings,
                        sentence_words=sentence.words,
                        word_index=idx,
                        surface_text=word.text,
                    )
                lemma = best["lemma"]
                if self._needs_translit and self._from_fst_translit:
                    lemma = self._from_fst_translit.transliterate(lemma)

                word.lemma = lemma
                word.upos = self._tag_mapper.to_ud_pos(best["pos"])
                feat_tags = list(best["feats"])
                if best["pos"] in ("qst", "encl"):
                    # The question clitic carries its type in the POS slot.
                    feat_tags.insert(0, "qst")
                raw_feats = self._tag_mapper.to_ud_feats(feat_tags, pos=best["pos"])
                word.feats = self._normalize_ud_feats_for_upos(word.upos, raw_feats)

        log_extra = ""
        if self._needs_translit and self.script and self._apertium_script:
            log_extra = f"(translit:{self.script}->{self._apertium_script})"
        doc._processor_log.append(f"morph:apertium-hfst-{self.lang}{log_extra}")
        return doc

    @staticmethod
    def _is_punctuation_token(text: str) -> bool:
        if not text:
            return False
        return all(unicodedata.category(ch).startswith("P") for ch in text)

    @staticmethod
    def _is_question_particle(text: str) -> bool:
        """Return True if *text* looks like a Turkic question particle.

        Covers the common vowel-harmony sets of the languages with a transducer:
        Latin-script (mi/mı/mu/mü/my, ma/me, ba/be/pa/pe) and Cyrillic-script
        (мы/ме/мо/мү, ма/ме, ба/бе/па/пе, дуо, бе).
        """
        _QUESTION_PARTICLES = {
            # Latin-script question particles
            "mi", "mı", "mu", "mü", "my",
            "ma", "me",
            "ba", "be", "pa", "pe",
            # Cyrillic-script question particles
            "мы", "ме", "мо", "мү",
            "ма", "ба", "бе", "па", "пе", "по",
            # Yakut / Tuvan
            "дуо", "дë", "до", "ду",
        }
        return text.lower() in _QUESTION_PARTICLES

    def _normalize_for_lookup(self, surface: str) -> str:
        normalized = unicodedata.normalize("NFKC", surface)
        # Remove zero-width characters that can appear from copy/paste.
        normalized = "".join(ch for ch in normalized if ch not in {"\u200b", "\u200c", "\u200d", "\ufeff"})

        apostrophe_variants = {
            "\u2019",  # right single quotation mark
            "\u2018",  # left single quotation mark
            "\u02bc",  # modifier letter apostrophe
            "\u02bb",  # modifier letter turned comma
            "\u02b9",  # modifier letter prime
            "\u0060",  # grave accent
            "\u00b4",  # acute accent
            "\u02ca",  # modifier letter acute accent
            "\u02cb",  # modifier letter grave accent
            "\u2032",  # prime
            "\u02bd",  # modifier letter reversed comma
        }
        normalized = "".join("'" if ch in apostrophe_variants else ch for ch in normalized)
        normalized = re.sub(r"'+", "'", normalized)
        if normalized.endswith("'") and len(normalized) > 1:
            normalized = normalized.rstrip("'")
        # ӊ for ң, as on many Kyrgyz and Tuvan websites
        return own_ng_letter(normalized, self.lang)

    def _normalize_hyphens(self, text: str) -> str:
        return "".join("-" if ch in self._HYPHEN_CHARS else ch for ch in text)

    def _select_fst_file(self, model_path: Path, kind: str) -> Optional[Path]:
        """Pick the main ``*.{kind}.hfst`` transducer in ``model_path``.

        Apertium releases can ship several transducers side by side, e.g.
        ``krc.automorf.hfst``, ``krc@Cyrl.automorf.hfst`` and
        ``krc@Seegmiller.automorf.hfst`` (a romanisation), or
        ``uzb_guesser.automorf.hfst``. ``glob()`` order is filesystem
        dependent, so choose deterministically: ``{lang}.{kind}.hfst``, then
        ``{lang}@{script}.{kind}.hfst``, then any non-guesser, non-variant file.
        """
        files = sorted(model_path.glob(f"*.{kind}.hfst"))
        if not files:
            return None
        by_name = {f.name: f for f in files}
        script = str(self._apertium_script) if self._apertium_script else None
        for name in (
            f"{self.lang}.{kind}.hfst",
            f"{self.lang}@{script}.{kind}.hfst" if script else None,
        ):
            if name and name in by_name:
                return by_name[name]
        plain = [f for f in files if "@" not in f.name and "guesser" not in f.name]
        return (plain or files)[0]

    # Combining marks used only to mark stress (e.g. Karachay-Balkar "барды́").
    _STRESS_MARKS = {"\u0300", "\u0301"}

    @classmethod
    def _strip_stress_marks(cls, text: str) -> str:
        decomposed = unicodedata.normalize("NFD", text)
        stripped = "".join(ch for ch in decomposed if ch not in cls._STRESS_MARKS)
        return unicodedata.normalize("NFC", stripped)

    @staticmethod
    def _strip_diacritics(text: str) -> str:
        decomposed = unicodedata.normalize("NFD", text)
        stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
        return unicodedata.normalize("NFC", stripped)

    def _lookup_variants(self, surface: str) -> list[str]:
        candidates: list[str] = []

        def add(value: str) -> None:
            if value and value not in candidates:
                candidates.append(value)

        normalized = self._normalize_hyphens(self._normalize_for_lookup(surface))
        add(surface)
        add(self._lower(surface))
        add(normalized)
        add(self._lower(normalized))

        # Remove stress accents only (keeps й, ё, ў, ӑ, ...).
        destressed = self._strip_stress_marks(normalized)
        add(destressed)
        add(self._lower(destressed))

        stripped = self._strip_diacritics(normalized)
        add(stripped)
        add(self._lower(stripped))

        return candidates

    def _analyze_with_fallback(self, surface: str) -> list[dict]:
        for variant in self._lookup_variants(surface):
            readings = self._analyze(variant)
            if readings:
                return readings
        return []

    def _word_readings(self, surface: str, sentence_words: list, word_index: int) -> list[dict]:
        """Readings of a word in its sentence.

        The first word of a sentence is capitalised anyway. If the transducer only has a name
        for it (Turkish *Ben*, Uzbek *Men*), the readings of the lower-case word (the pronoun
        "I") are added, so that the disambiguation can choose.
        """
        readings = self._analyze_with_fallback(surface)
        if (
            readings
            and surface[:1].isupper()
            and all(r["pos"] == "np" for r in readings)
            and self._is_sentence_initial(sentence_words, word_index)
        ):
            known = {r["raw"] for r in readings}
            lowered = self._analyze(self._lower(self._normalize_for_lookup(surface)))
            readings = readings + [r for r in lowered if r["raw"] not in known]
        return readings

    def _lower(self, text: str) -> str:
        """Lower case with the dotted and dotless i of the language (*Irmak* -> *ırmak*)."""
        from turkicnlp.processors.morpheme_tokenizer import _turkic_lower

        return _turkic_lower(text, self.lang)

    def _lexeme_key(self, text: str) -> str:
        normalized = self._normalize_hyphens(self._normalize_for_lookup(text))
        normalized = self._strip_diacritics(normalized)
        return normalized.lower()

    @staticmethod
    def _is_cased_script(text: str) -> bool:
        for ch in text:
            if ch.isalpha():
                return ch.lower() != ch.upper()
        return False

    @staticmethod
    def _is_numeric_token(text: str) -> bool:
        has_digit = False
        for ch in text:
            if unicodedata.category(ch) == "Nd":
                has_digit = True
                continue
            if ch in {".", ",", "/", "-", "%", "+"}:
                continue
            return False
        return has_digit

    def _fallback_for_unknown(
        self,
        text: str,
        sentence_words: Optional[list] = None,
        word_index: Optional[int] = None,
    ) -> Optional[dict[str, str]]:
        if not text:
            return None
        if self._is_numeric_token(text):
            return {"lemma": text, "upos": "NUM", "feats": "NumType=Card"}

        normalized = self._normalize_for_lookup(text)
        if (
            self.lang in APOSTROPHE_SUFFIX_LANGS
            and "'" in normalized
            and self._is_cased_script(text)
            and text[:1].isupper()
        ):
            # Proper name + suffix (Türkiye'de, Kur'an'ı): split at the last apostrophe.
            stem, suffix = normalized.rsplit("'", 1)
            if stem and suffix.isalpha() and len(suffix) <= 4:
                return {"lemma": stem, "upos": "PROPN", "feats": "_"}

        known = self._lookup_turkiclex(text, sentence_words, word_index)
        if known:
            return known

        hyphenated = self._normalize_hyphens(normalized)
        if "-" in hyphenated:
            parts = [p for p in hyphenated.split("-") if p]
            if len(parts) == 2:
                left_key = self._lexeme_key(parts[0])
                right_key = self._lexeme_key(parts[1])
                if left_key == right_key:
                    return {"lemma": self._lower(parts[0]), "upos": "ADV", "feats": "_"}

        if self._is_cased_script(text) and text[:1].isupper():
            if not self._is_sentence_initial(sentence_words, word_index):
                return {"lemma": self._normalize_for_lookup(text), "upos": "PROPN", "feats": "_"}

        # Lexicon fallback: known closed-class words not handled by FST heuristics.
        lex_entries = self._lookup_lexicon(text)
        if lex_entries:
            upos, feats = lex_entries[0]
            return {"lemma": self._lower(text), "upos": upos, "feats": feats}

        return None

    def _lookup_turkiclex(
        self,
        text: str,
        sentence_words: Optional[list] = None,
        word_index: Optional[int] = None,
    ) -> Optional[dict[str, str]]:
        """Analysis of a word the transducer doesn't know, from the TurkicLex lexicon."""
        if self._lex is None:
            return None
        from turkicnlp.processors.lexicon import lemma_text

        # Capitalised inside a sentence: a name, unless the lexicon only has another word.
        inside = (
            self._is_cased_script(text)
            and text[:1].isupper()
            and not self._is_sentence_initial(sentence_words, word_index)
        )
        closed = self._lookup_lexicon(text)
        if closed and not inside:
            return None  # the curated closed-class list knows better
        for a in self._lex.analyze(text, "PROPN" if inside else None):
            if a.upos in ("X", "SYM") or (inside and a.upos != "PROPN"):
                continue
            return {
                "lemma": lemma_text(a, self._lex, self._model_spelling),
                "upos": a.upos,
                "feats": self._normalize_ud_feats_for_upos(a.upos, a.feats),
            }
        return None

    @staticmethod
    def _is_sentence_initial(sentence_words: Optional[list], word_index: Optional[int]) -> bool:
        if sentence_words is None or word_index is None:
            return False
        for i, word in enumerate(sentence_words):
            if word.text and not all(unicodedata.category(ch).startswith("P") for ch in word.text):
                return i == word_index
        return False

    def _lookup_lexicon(self, text: str) -> list[tuple[str, str]]:
        """Look up *text* in the closed-class lexicon.

        Returns a list of ``(upos, feats)`` tuples, or an empty list.
        When transliteration is active (e.g. Latin Kazakh → Cyrillic FST),
        also checks the transliterated form so the Cyrillic lexicon matches.
        """
        entries = self._lexicon.get(self._lower(text))
        if entries:
            return entries
        if self._needs_translit and self._to_fst_translit:
            try:
                translit_key = self._lower(self._to_fst_translit.transliterate(text))
                entries = self._lexicon.get(translit_key)
                if entries:
                    return entries
            except Exception:
                pass
        return []

    def _tagger_disambiguate(
        self,
        sentence_words: list,
        readings_by_word: list[Optional[list[dict]]],
    ) -> Optional[list[Optional[dict]]]:
        if not self._tagger_cmd or not self._tagger_args:
            return None
        if not any(readings for readings in readings_by_word if readings is not None):
            return None

        stream = self._build_apertium_stream(sentence_words, readings_by_word)
        if stream is None:
            return None

        result = self._run_apertium_tagger(stream)
        if result is None:
            return None

        return self._parse_tagger_output(result, readings_by_word)

    def _build_apertium_stream(
        self,
        sentence_words: list,
        readings_by_word: list[Optional[list[dict]]],
    ) -> Optional[str]:
        units: list[str] = []
        for word, readings in zip(sentence_words, readings_by_word):
            surface = word.text
            if readings is None:
                units.append(f"^{surface}/{surface}<punct>$")
                continue
            if not readings:
                units.append(f"^{surface}/*{surface}$")
                continue
            analyses = "/".join(self._analysis_to_stream(r) for r in readings)
            units.append(f"^{surface}/{analyses}$")
        return " ".join(units) if units else None

    @staticmethod
    def _analysis_to_stream(reading: dict) -> str:
        tags = "".join(f"<{t}>" for t in [reading["pos"]] + reading.get("feats", []))
        return f"{reading['lemma']}{tags}"

    def _run_apertium_tagger(self, stream: str) -> Optional[str]:
        cmd = [self._tagger_cmd, *self._tagger_args]
        try:
            result = subprocess.run(
                cmd,
                input=stream,
                text=True,
                capture_output=True,
                check=False,
            )
        except Exception:
            return None
        if result.returncode != 0:
            return None
        return result.stdout

    def _parse_tagger_output(
        self,
        output: str,
        readings_by_word: list[Optional[list[dict]]],
    ) -> Optional[list[Optional[dict]]]:
        units = re.findall(r"\^([^$]+)\$", output)
        if not units or len(units) != len(readings_by_word):
            return None

        selected: list[Optional[dict]] = []
        for unit, readings in zip(units, readings_by_word):
            if readings is None:
                selected.append(None)
                continue
            # "-p" output keeps the surface form (^surface/analysis$); plain
            # "-g" output has only the chosen analysis (^analysis$).
            parts = unit.split("/")
            analysis = parts[1] if len(parts) >= 2 else parts[0]
            parsed = self._parse_stream_analysis(analysis)
            if parsed is None:
                selected.append(None)
                continue
            lemma, pos, feats = parsed
            match = self._match_reading(readings, lemma, pos, feats)
            selected.append(match)
        return selected

    @staticmethod
    def _parse_stream_analysis(analysis: str) -> Optional[tuple[str, str, list[str]]]:
        lemma_match = re.match(r"^([^<]+)", analysis)
        if not lemma_match:
            return None
        lemma = lemma_match.group(1)
        tags = [t for t in re.findall(r"<([^>]+)>", analysis) if t]
        if not tags:
            return None
        return lemma, tags[0], tags[1:]

    @staticmethod
    def _match_reading(readings: list[dict], lemma: str, pos: str, feats: list[str]) -> Optional[dict]:
        for reading in readings:
            if reading.get("lemma") == lemma and reading.get("pos") == pos and reading.get("feats") == feats:
                return reading
        return None

    @staticmethod
    def _normalize_ud_feats_for_upos(upos: str, feats: str) -> str:
        if not feats or feats == "_":
            return "_"

        allowed_prefixes = {
            "VERB": (
                "Aspect=",
                "Evident=",
                "Mood=",
                "Number=",
                "Person=",
                "Clusivity=",
                "Polarity=",
                "Tense=",
                "VerbForm=",
                "Voice=",
            ),
            "AUX": (
                "Aspect=",
                "Evident=",
                "Mood=",
                "Number=",
                "Person=",
                "Clusivity=",
                "Polarity=",
                "Tense=",
                "VerbForm=",
                "Voice=",
            ),
            "NOUN": (
                "Case=",
                "Number=",
                "Gender=",
                "Number[psor]=",
                "Person[psor]=",
            ),
            "PROPN": (
                "Case=",
                "Number=",
                "Gender=",
                "Number[psor]=",
                "Person[psor]=",
            ),
            "PRON": (
                "Case=",
                "Number=",
                "Person=",
                "PronType=",
                "Reflex=",
            ),
            "DET": (
                "Case=",
                "Number=",
                "Person=",
                "PronType=",
                "Reflex=",
            ),
            "ADJ": (
                "Case=",
                "Degree=",
                "Number=",
                "Gender=",
            ),
            "ADV": (
                "Degree=",
                "Polarity=",
                "AdvType=",
                "PronType=",
            ),
            "NUM": (
                "Case=",
                "Number=",
                "NumType=",
                "Gender=",
            ),
            "PART": (
                "PartType=",
                "Polarity=",
            ),
            "ADP": ("AdpType=", "Case="),
            "CCONJ": (),
            "SCONJ": (),
            "INTJ": (),
            "PUNCT": (),
            "SYM": (),
            "X": (),
        }

        prefixes = allowed_prefixes.get(upos)
        if prefixes is None:
            return feats

        kept = [f for f in feats.split("|") if any(f.startswith(p) for p in prefixes)]
        return "|".join(sorted(kept)) if kept else "_"

    def _analyze(self, surface: str) -> list[dict]:
        """Look up a surface form in the HFST transducer.

        Returns:
            List of readings, each as ``{"lemma": str, "pos": str, "feats": list[str]}``.
        """
        if self._analyzer is None:
            return []

        try:
            results = self._analyzer.lookup(surface)
        except Exception:
            return []

        readings: list[dict] = []
        for output_str, weight in results:
            if isinstance(output_str, bytes):
                output_str = output_str.decode("utf-8", errors="ignore")
            clean = output_str.strip()
            if not clean:
                continue
            if "\t" in clean:
                clean = clean.split("\t")[-1]
            if clean.startswith("^") and clean.endswith("$"):
                clean = clean[1:-1]
            if "/" in clean:
                clean = clean.split("/")[-1]
            # Strip HFST/internal marker tokens from analyses.
            clean = re.sub(r"@[^@]+@", "", clean)

            lemma_match = re.match(r"^([^<]+)", clean)
            if not lemma_match:
                continue
            lemma = lemma_match.group(1)

            tags = [t for t in re.findall(r"<([^>]+)>", clean) if t]
            if not tags:
                continue

            readings.append(
                {
                    "lemma": lemma,
                    "pos": tags[0],
                    "feats": tags[1:],
                    "weight": weight,
                    "raw": output_str,
                }
            )

        return readings

    def _disambiguate(
        self,
        readings: list[dict],
        sentence_words: Optional[list] = None,
        word_index: Optional[int] = None,
        surface_text: Optional[str] = None,
    ) -> dict:
        """Pick the best reading from multiple analyses."""
        if not readings:
            return {"lemma": "", "pos": "x", "feats": []}
        if len(readings) == 1:
            return readings[0]

        pos_priority = {
            "v": 0,
            "vaux": 1,
            "n": 2,
            "np": 3,
            "adj": 4,
            "adv": 5,
            "prn": 6,
            "det": 7,
        }

        def next_is_question_particle() -> bool:
            if sentence_words is None or word_index is None:
                return False
            for j in range(word_index + 1, len(sentence_words)):
                if self._is_punctuation_token(sentence_words[j].text):
                    continue
                return self._is_question_particle(sentence_words[j].text)
            return False

        def is_final_lexical_position() -> bool:
            if sentence_words is None or word_index is None:
                return False
            for j in range(len(sentence_words) - 1, -1, -1):
                if not self._is_punctuation_token(sentence_words[j].text):
                    return j == word_index
            return False

        final_lexical = is_final_lexical_position()
        attested = self._attested_readings(surface_text) if surface_text else set()
        if attested and any(
            f.startswith("gpr_past") or f.startswith("gna_perf") or f.startswith("prc_perf")
            for r in readings for f in r.get("feats", [])
        ):
            # Dictionaries also list participles and converbs as adjectives or nouns
            # (kalgan, olib): keep the verb.
            own = self._lemma_key(surface_text)
            attested = {(k, u) for k, u in attested if k != own or u not in ("ADJ", "NOUN")}

        def context_score(reading: dict) -> int:
            score = 0
            pos = reading.get("pos")
            feats = set(reading.get("feats", []))
            verbal_tags = {
                "past",
                "pres",
                "fut",
                "aor",
                "ifi",
                "ind",
                "imp",
                "opt",
                "cond",
                "neces",
                "prog",
                "pass",
                "rcp",
                "inf",
                "ger",
                "part",
                "cvb",
            }
            case_tags = {"nom", "gen", "dat", "acc", "abl", "loc", "ins", "equ"}
            has_verbal_tags = bool(feats.intersection(verbal_tags))
            has_case_tags = bool(feats.intersection(case_tags))
            if final_lexical:
                if pos in {"v", "vaux"}:
                    score += 3
                if pos in {"n", "np"}:
                    score -= 2
                if feats.intersection({"past", "pres", "fut", "aor", "ifi"}):
                    score += 1
            else:
                # In Turkic SOV, finite verbs are rarely non-final.
                if (
                    pos in {"v", "vaux"}
                    and feats.intersection({"past", "pres", "fut", "aor", "ifi", "ind", "imp", "opt", "cond", "neces"})
                    and not next_is_question_particle()
                ):
                    score -= 2
            if pos in {"n", "np", "adj", "adv", "prn", "det", "num"} and has_verbal_tags:
                score -= 3
            if pos in {"v", "vaux"} and has_case_tags and "part" not in feats:
                score -= 1
            # Prefer proper-noun analyses for title-cased tokens in cased scripts.
            if surface_text and surface_text[:1].isupper():
                if pos == "np":
                    score += 1
                if pos in {"v", "vaux"} and "imp" in feats:
                    score -= 2
            # Lexicon boost: reward readings whose UPOS matches the lexicon entry.
            if surface_text is not None and self._lexicon:
                lex_entries = self._lookup_lexicon(surface_text)
                if lex_entries:
                    ud_pos = (
                        self._tag_mapper.to_ud_pos(pos)
                        if self._tag_mapper is not None
                        else None
                    )
                    if ud_pos is not None and ud_pos in {e[0] for e in lex_entries}:
                        score += 2
            # TurkicLex: the dictionaries list this word under this lemma and part of speech.
            if attested and self._tag_mapper is not None:
                key = (self._lemma_key(reading.get("lemma", "")), self._tag_mapper.to_ud_pos(pos))
                if key in attested:
                    score += 1
            return score

        def third_person_plural(reading: dict) -> bool:
            # Kazakh keldi is "he came" and "they came"; the transducers give both
            # readings the same weight and list the plural first. The singular is the
            # default, forms with -lAr have only the plural reading.
            feats = reading.get("feats", [])
            return any(a == "p3" and b == "pl" for a, b in zip(feats, feats[1:]))

        readings.sort(
            key=lambda r: (
                # Whole numbers mark guesses and rare readings. The Sakha transducer adds
                # corpus weights below 0.001: too small to outrank context and dictionary.
                round(r.get("weight", 0.0), 2),
                -context_score(r),
                pos_priority.get(r.get("pos", ""), 99),
                len(r.get("feats", [])),
                third_person_plural(r),
                r.get("weight", 0.0),
            )
        )
        return readings[0]

    def _lemma_key(self, lemma: str) -> str:
        from turkicnlp.lexicon.keys import fold_key

        return fold_key(lemma, self.lang)

    def _attested_readings(self, surface: str) -> set[tuple[str, str]]:
        """(lemma key, UPOS) pairs that TurkicLex lists for a word."""
        if self._lex is None:
            return set()
        from turkicnlp.lexicon import GUESSES
        from turkicnlp.processors.lexicon import verb_stem

        out = set()
        for a in self._lex.analyze(surface):
            if a.kind in GUESSES or a.upos == "X":
                continue
            out.add((self._lemma_key(a.lemma), a.upos))
            if a.upos in ("VERB", "AUX"):
                out.add((self._lemma_key(verb_stem(a.lemma, self.lang, self._lex)), a.upos))
        return out

    def generate(self, lemma: str, tags: list[str]) -> Optional[str]:
        """Generate a surface form from a lemma and morphological tags.

        Args:
            lemma: Base form (e.g. ``мектеп``).
            tags: Apertium-format tags (e.g. ``["n", "dat", "sg"]``).

        Returns:
            Generated surface form or ``None`` if generation is unavailable.
        """
        if self._generator is None:
            return None

        lemma_text = lemma
        if self._needs_translit and self._to_fst_translit:
            lemma_text = self._to_fst_translit.transliterate(lemma_text)

        tag_str = "".join(f"<{t}>" for t in tags)
        input_form = f"{lemma_text}{tag_str}"

        try:
            results = self._generator.lookup(input_form)
            if results:
                # (form, weight) pairs: lowest weight first.
                surface = sorted(results, key=lambda r: r[1])[0][0]
                if self._needs_translit and self._from_fst_translit:
                    surface = self._from_fst_translit.transliterate(surface)
                return surface
        except Exception:
            return None
        return None

    @property
    def available_for_generation(self) -> bool:
        """Whether this processor can generate surface forms."""
        return self._generator is not None

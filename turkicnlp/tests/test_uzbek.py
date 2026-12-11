"""Uzbek defaults and adapters, without downloading pretrained models."""

import unicodedata

import pytest

from turkicnlp.models.document import Document
from turkicnlp.pipeline import Pipeline
from turkicnlp.processors.base import Processor
from turkicnlp.processors.morpheme_tokenizer import Morpheme, MorphemeTokenizer
from turkicnlp.processors.sp_tokenizer import MorphemeAwareSPTokenizer
from turkicnlp.processors.tokenizer import RegexTokenizer
from turkicnlp.scripts import Script
from turkicnlp.scripts.transliterator import Transliterator
from turkicnlp.scripts.uzbek import from_model, normalize, to_model


@pytest.mark.parametrize('text', [
    'Özbekiston şaharlari', 'ĞÖZA ÇOY ŞAHAR', 'Ishoq va şaharlik',
    "ma'no mö'jiza ng", 'Ş Ç Ö Ğ', '',
])
def test_model_round_trip(text):
    assert from_model(to_model(text)) == text
    assert from_model(to_model(unicodedata.normalize('NFD', text))) == text


@pytest.mark.parametrize('apostrophe', ["'", '‘', '’', 'ʻ', 'ʼ', 'ʹ', '`'])
def test_model_apostrophes(apostrophe):
    assert from_model(f'O{apostrophe}zbekiston g{apostrophe}öza Is{apostrophe}hoq') == 'Özbekiston ğöza Ishoq'


def test_default_does_not_depend_on_nearby_legacy_letters():
    tr = Transliterator('uzb', Script.LATIN, Script.CYRILLIC)
    assert tr.transliterate('Ishoq') == 'Исҳоқ'
    assert tr.transliterate("Ishoq choy o'zbek") == 'Исҳоқ чой ўзбек'
    assert tr.transliterate('Şahar çoy ö ğ') == 'Шаҳар чой ў ғ'


class ModelAnnotations(Processor):
    NAME = 'morph'
    PROVIDES = ['lemma']

    def load(self, model_path):
        pass

    def process(self, doc):
        for sentence in doc.sentences:
            sentence.correction = sentence.text
            sentence.corrections = [(sentence.text, sentence.text)]
        for word in doc.words:
            word.lemma = word.text.lower()
            word._morphemes = [Morpheme(word.text, 'STEM')]
            word._morpheme_segments = [word.text]
        return doc


def pipeline(script=None):
    pipe = Pipeline('uzb', processors=['tokenize'], script=script, tokenize_backend='rule')
    tokenizer = RegexTokenizer(lang='uzb')
    tokenizer.load('')
    pipe._processors = [tokenizer, ModelAnnotations(lang='uzb')]
    pipe._owners = pipe._field_owners()
    return pipe


@pytest.mark.parametrize('script,text', [
    (None, 'Özbekiston, şaharlik Ishoq!'),
    ('Latn', 'Özbekiston, şaharlik Ishoq!'),
    ('Cyrl', 'Ўзбекистон, шаҳарлик Исҳоқ!'),
])
def test_pipeline_and_batch_restore_surfaces_offsets_and_annotations(script, text):
    pipe = pipeline(script)
    docs = [pipe(text), *pipe.batch([text, text])]
    for doc in docs:
        assert doc.text == text
        assert "shaharlik" in doc._model_text
        assert doc.corrected_text == text
        assert doc.sentences[0].corrections == [(text, text)]
        for word in doc.words:
            assert text[word.start_char:word.end_char] == word.text
            assert word.lemma == word.text.lower()
            assert word._morpheme_segments == [word.text]
            assert word._morphemes[0].surface == word.text


def test_standalone_morphemes_use_new_letters():
    tokenizer = MorphemeTokenizer(lang='uzb')
    tokenizer._loaded = True
    for word in ['şaharlar', 'öğil', 'çoy', 'Ishoq']:
        result = tokenizer.segment(word)
        assert result.word == word
        assert ''.join(result.segments) == word
        assert tokenizer.segment(word).segments == result.segments


class FakeSP:
    def encode(self, text, out_type=int):
        self.input = text
        return [text] if out_type is str else [1]

    def decode(self, ids):
        return self.input


def test_sentencepiece_standalone_and_pipeline_use_identical_model_input():
    sp = MorphemeAwareSPTokenizer(lang='uzb')
    sp.sp = FakeSP()
    text = 'Şahar Ishoq'
    sp.tokenize_ids(text)
    assert sp.sp.input == "Shahar Is'hoq"
    assert sp.decode([1]) == text
    pipe = pipeline('Latn')
    pipe._processors.append(sp)
    doc = pipe(text)
    assert doc.sentences[0].sp_tokens == ['Shahar', "Is'hoq"]
    assert sp.sp.input == "Is'hoq"


def test_nllb_adapts_input_once_and_output(monkeypatch):
    from turkicnlp.processors.translate import NLLBTranslateProcessor

    proc = NLLBTranslateProcessor(lang='uzb')
    proc._loaded = True
    proc._uzbek_latin_in = proc._uzbek_latin_out = True
    seen = []
    monkeypatch.setattr(proc, '_translate_texts', lambda texts: seen.extend(texts) or texts)
    doc = proc.process(Document(text='Şahar Ishoq', lang='uzb'))
    assert seen == ["Shahar Is'hoq"]
    assert doc.translation == 'Şahar Ishoq'
    seen.clear()
    doc = Document(text="Shahar Is'hoq", lang='uzb')
    doc._original_text = 'Şahar Ishoq'
    assert proc.process(doc).translation == 'Şahar Ishoq'
    assert seen == ["Shahar Is'hoq"]


@pytest.mark.parametrize('target,raw,expected', [
    ('uzb', "O'zbekiston shaharlari", 'Özbekiston şaharlari'),
    ('uzb_Latn', 'Özbekiston şaharlari', 'Özbekiston şaharlari'),
    ('Uzbek', 'shahar', 'şahar'),
    ('uzb', "Is'hoq shaharda", 'Ishoq şaharda'),
    ('uzb_Cyrl', 'Ўзбекистон', 'Ўзбекистон'),
    ('tur', 'şehir', 'şehir'),
])
def test_llm_translation_default(monkeypatch, target, raw, expected):
    from turkicnlp.processors.llm_backend import LLMTranslateProcessor

    proc = LLMTranslateProcessor(lang='eng', config={'tgt_lang': target})
    monkeypatch.setattr(proc, '_messages', lambda *a, **kw: [])
    monkeypatch.setattr(proc, '_run', lambda *a: [raw])
    monkeypatch.setattr(proc, '_log', lambda *a: None)
    doc = proc.process(Document(text='Uzbekistan', lang='eng'))
    assert doc.translation == expected
    assert doc.sentences[0].translation == expected


# ---------------------------------------------------------------------------
# normalize: input in the 1995 or the 2026 alphabet
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('text,expected', [
    # 1995 spelling, including sh without any other 1995 marker
    ('Toshkent shahri', 'Toşkent şahri'),
    ('SHAHAR CHOY', 'ŞAHAR ÇOY'),
    ("Oʻzbekiston shaharlari", 'Özbekiston şaharlari'),
    ("tog' va bog'", 'toğ va boğ'),
    ("'shahar' dedi", "'şahar' dedi"),
    # s + h: written sʼh, or a known stem in 1995 text
    ('Isʼhoq shaharda', 'Ishoq şaharda'),
    ("Ishoq choy o'zbek", 'Ishoq çoy özbek'),
    ('Mushaf va ashob', 'Mushaf va ashob'),
    # 2026 spelling is left as it is; its sh is s + h
    ('Toşkent şahri', 'Toşkent şahri'),
    ('Ğaybulla Ishoq şaharda', 'Ğaybulla Ishoq şaharda'),
    # mixed text: a word's own letters decide, otherwise the majority
    ("O'zbekiston, o'zbek shahri va Ishoq şaharda", "Özbekiston, özbek şahri va Ishoq şaharda"),
    ("Özbekiston şaharlari va Ishoq", "Özbekiston şaharlari va Ishoq"),
    # tutuq belgisi and non-Uzbek apostrophes are kept
    ('maʼlumot, sanʼat', 'maʼlumot, sanʼat'),
    ("Google's", "Google's"),
])
def test_normalize_detects_spelling(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize('text', [
    'Toshkent shahri', 'Toşkent şahri', "Ishoq choy o'zbek", 'SHAHAR CHOY',
])
def test_normalize_is_idempotent(text):
    assert normalize(normalize(text)) == normalize(text)


@pytest.mark.parametrize('old,new', [
    ("Toshkent shahrida choy ichdik", 'Toşkent şahrida çoy içdik'),
    ("Oʻzbekiston togʻlari", 'Özbekiston toğlari'),
])
def test_old_and_new_spelling_agree(old, new):
    for target in (Script.CYRILLIC, Script.COMMON_TURKIC):
        tr = Transliterator('uzb', Script.LATIN, target)
        assert tr.transliterate(old) == tr.transliterate(new)
    assert to_model(old) == to_model(new)

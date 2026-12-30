"""Regression tests for transliteration fixes (issues A3, B13, B14)."""

from __future__ import annotations

import unicodedata

import pytest

from turkicnlp.scripts import Script
from turkicnlp.scripts.transliterator import (
    CTS_ALPHABET,
    CTS_EXTENSIONS,
    TRANSLITERATION_TABLES,
    Transliterator,
    own_ng_letter,
)

L, C, A, T, R = (Script.LATIN, Script.CYRILLIC, Script.PERSO_ARABIC,
                 Script.COMMON_TURKIC, Script.OLD_TURKIC_RUNIC)


def tr(lang: str, src: Script, tgt: Script, text: str) -> str:
    return Transliterator(lang, src, tgt).transliterate(text)


# ---------------------------------------------------------------------------
# A3: Old Turkic runes
# ---------------------------------------------------------------------------

# Independent expectation, keyed by the last word of the Unicode name.
_EXPECTED_RUNE = {
    "A": "a", "AE": "ä", "I": "ı", "E": "e", "O": "o", "OE": "ö",
    "AB": "b", "AEB": "b", "AG": "g", "AEG": "g", "AD": "d", "AED": "d",
    "EZ": "z", "AY": "y", "AEY": "y", "AEK": "k", "OEK": "k",
    "AL": "l", "AEL": "l", "ELT": "lt", "EM": "m", "AN": "n", "AEN": "n",
    "ENT": "nt", "ENC": "nch", "ENY": "ny", "ANG": "ŋ", "ENG": "ŋ",
    "AENG": "ŋ", "EP": "p", "OP": "op", "IC": "ch", "EC": "ch",
    "AQ": "q", "IQ": "q", "OQ": "q", "AR": "r", "AER": "r",
    "AS": "s", "AES": "s", "ASH": "sh", "ESH": "sh",
    "AT": "t", "AET": "t", "OT": "ot", "BASH": "bash",
}


class TestOldTurkic:
    def test_every_assigned_code_point_is_name_consistent(self) -> None:
        t = Transliterator("otk", R, L)
        seen = 0
        for cp in range(0x10C00, 0x10C50):
            name = unicodedata.name(chr(cp), None)
            if name is None:
                assert chr(cp) not in TRANSLITERATION_TABLES["otk_Orkh_to_Latn"]
                continue
            assert name.startswith("OLD TURKIC LETTER ")
            suffix = name.rsplit(" ", 1)[1]
            assert t.transliterate(chr(cp)) == _EXPECTED_RUNE[suffix], name
            seen += 1
        assert seen == 73  # U+10C00..U+10C48

    def test_turk(self) -> None:
        # 𐱅 ORKHON AET, 𐰇 ORKHON OE, 𐰼 ORKHON AER, 𐰚 ORKHON AEK
        assert tr("otk", R, L, "𐱅𐰇𐰼𐰚") == "törk"
        assert tr("otk", R, L, "\U00010C45\U00010C07\U00010C3C\U00010C1A") == "törk"

    def test_bash_is_a_letter_not_separator(self) -> None:
        assert tr("otk", R, L, "\U00010C48") == "bash"

    def test_word_separator(self) -> None:
        assert tr("otk", R, L, "𐱅𐰇𐰼𐰚:𐰉𐰆𐰑𐰣") == "törk:bodn"
        assert tr("otk", R, L, "𐱅𐰇𐰼𐰚⁚") == "törk:"


# ---------------------------------------------------------------------------
# B13: all-caps handling
# ---------------------------------------------------------------------------


class TestAllCaps:
    @pytest.mark.parametrize("lang,src,tgt,text,expected", [
        ("uzb", C, L, "ШАҲАР", "ŞAHAR"),
        ("uzb", C, L, "Шаҳар", "Şahar"),
        ("uzb", C, L, "Ш", "Ş"),
        ("uzb", C, L, "ЧОЙ ЁКИ ЮЗ", "ÇOY YOKI YUZ"),
        ("uzb", C, L, "ЕР", "YER"),
        ("kaz", C, L, "ЩУКА", "ŞTŞUKA"),
        ("kaz", C, L, "Щука", "Ştşuka"),
        ("kaz", C, L, "ЖАЯУ", "JAİAU"),
        ("kaz", C, L, "ЧАЙ", "TŞAİ"),
        ("tuk", C, L, "ЕЛ", "ÝEL"),
        ("tuk", C, L, "ЩЁТКА", "ŞÇÝOTKA"),
        ("tat", C, L, "ЕЛ", "YEL"),
        ("kaa", C, L, "ШАҲАР", "SHAHAR"),
        ("crh", C, L, "КЪЫРЫМ", "QIRIM"),
        ("aze", C, L, "ЈАХШЫ", "YAXŞI"),
        ("tur", L, T, "İSTANBUL", "İSTANBUL"),
        ("kir", C, T, "ЖИГИТ", "CİGİT"),
        ("uzb", L, C, "ŞAHAR", "ШАҲАР"),
        ("uzb", L, C, "SHAHAR CHOY", "ШАҲАР ЧОЙ"),  # 1995 spelling detected
        ("uzb", L, C, "MAS'UL", "МАСЪУЛ"),
        ("kaz", L, C, "ŞTŞUKA", "ЩУКА"),
    ])
    def test_all_caps(self, lang, src, tgt, text, expected) -> None:
        assert tr(lang, src, tgt, text) == expected

    def test_mixed_sentence(self) -> None:
        assert tr("uzb", C, L, "ШАҲАР ва Шаҳар") == "ŞAHAR va Şahar"


# ---------------------------------------------------------------------------
# B14: table fixes
# ---------------------------------------------------------------------------


class TestUzbek:
    def test_s_h_cyrl_to_latn(self) -> None:
        # 2026 alphabet: sh is s + h, so no separator is needed
        assert tr("uzb", C, L, "Исҳоқ") == "Ishoq"
        assert tr("uzb", C, L, "ИСҲОҚ") == "ISHOQ"
        assert tr("uzb", C, L, "шаҳар") == "şahar"

    @pytest.mark.parametrize("text", ["Isʼhoq", "Is'hoq", "Is’hoq"])
    def test_s_h_latn_to_cyrl(self, text: str) -> None:
        assert tr("uzb", L, C, text) == "Исҳоқ"

    def test_s_h_round_trip(self) -> None:
        for word in ["Исҳоқ", "асҳоб", "шаҳар", "Ўзбекистон", "ғўза", "чой", "мўъжиза"]:
            assert tr("uzb", L, C, tr("uzb", C, L, word)) == word

    @pytest.mark.parametrize("text,expected", [
        ("qo'ng'iroq", "қўнғироқ"),
        ("qoʻngʻiroq", "қўнғироқ"),
        ("boşlang'ich", "бошланғич"),
        ("yong'oq", "ёнғоқ"),
        ("Qorong'u", "Қоронғу"),
        ("QO'NG'IROQ", "ҚЎНҒИРОҚ"),
        ("dengiz", "денгиз"),
        ("tong", "тонг"),
    ])
    def test_n_gh_latn_to_cyrl(self, text: str, expected: str) -> None:
        assert tr("uzb", L, C, text) == expected

    def test_n_gh_round_trip(self) -> None:
        for word in ["қўнғироқ", "ёнғоқ", "бошланғич", "денгиз"]:
            assert tr("uzb", L, C, tr("uzb", C, L, word)) == word

    @pytest.mark.parametrize("text,expected", [
        ("qo'ng'iroq", "qönğiroq"),
        ("Qorong'u", "Qoronğu"),
        ("dengiz", "deñiz"),
    ])
    def test_n_gh_latn_to_cts(self, text: str, expected: str) -> None:
        assert tr("uzb", L, T, text) == expected

    @pytest.mark.parametrize("apos", ["'", "‘", "’", "ʻ", "ʼ"])
    def test_latn_to_cts_apostrophe_variants(self, apos: str) -> None:
        assert tr("uzb", L, T, f"o{apos}g{apos}il") == "öğil"
        assert tr("uzb", L, T, f"O{apos}zbekiston") == "Özbekiston"
        assert tr("uzb", L, T, f"yo{apos}q") == "yöq"

    def test_latn_to_cts_s_h(self) -> None:
        assert tr("uzb", L, T, "Isʼhoq") == "İshoq"
        assert tr("uzb", C, T, "Исҳоқ") == "İshoq"

    @pytest.mark.parametrize("text,expected", [
        ("ketsa", "кетса"),
        ("aytsa", "айтса"),
        ("ketsin", "кетсин"),
        ("oʻtsa", "ўтса"),
        ("politsiya", "полиция"),
        ("litsey", "лицей"),
        ("tsex", "цех"),
    ])
    def test_latn_to_cyrl_ts_context(self, text: str, expected: str) -> None:
        assert tr("uzb", L, C, text) == expected

    @pytest.mark.parametrize("text,expected", [
        ("qoʻngʻiroq", "қўнғироқ"),
        ("boşlangʻich", "бошланғич"),
        ("qönğiroq", "қўнғироқ"),
        ("boşlanğich", "бошланғич"),
        ("yongʻoq", "ёнғоқ"),
        ("Qorongʻu", "Қоронғу"),
    ])
    def test_latn_to_cyrl_ng_before_g_apostrophe(
        self, text: str, expected: str
    ) -> None:
        assert tr("uzb", L, C, text) == expected

    @pytest.mark.parametrize("text,expected", [
        ("obyekt", "объект"),
        ("subyekt", "субъект"),
        ("inyeksiya", "инъекция"),
        ("premyera", "премьера"),
        ("barelyef", "барельеф"),
        ("konyunktura", "конъюнктура"),
        ("OBYEKT", "ОБЪЕКТ"),
    ])
    def test_latn_to_cyrl_y_after_consonant(
        self, text: str, expected: str
    ) -> None:
        assert tr("uzb", L, C, text) == expected

    @pytest.mark.parametrize("text,expected", [
        ("XV asr", "XV аср"),
        ("XXI asrda", "XXI асрда"),
        ("V asr", "V аср"),
        ("V. Lenin", "В. Ленин"),
    ])
    def test_latn_to_cyrl_roman_numerals(self, text: str, expected: str) -> None:
        assert tr("uzb", L, C, text) == expected

    @pytest.mark.parametrize("text,expected", [
        ("dil", "дил"),
        ("Dil bilan", "Дил билан"),
        ("Men dil örganaman", "Мен дил ўрганаман"),
        ("mil", "мил"),
        ("Mix", "Мих"),
        ("Vi", "Ви"),
        ("v asr", "в аср"),
    ])
    def test_latn_to_cyrl_numeral_letters_in_words(
        self, text: str, expected: str
    ) -> None:
        assert tr("uzb", L, C, text) == expected

    @pytest.mark.parametrize("text,expected", [
        ("объект", "obyekt"),
        ("цирк", "sirk"),
        ("концерт", "konsert"),
        ("политсия", "politsiya"),
    ])
    def test_cyrl_to_latn_loanword_context(self, text: str, expected: str) -> None:
        assert tr("uzb", C, L, text) == expected


class TestAzerbaijani:
    def test_je_cyrl_to_latn(self) -> None:
        assert tr("aze", C, L, "Јол") == "Yol"
        assert tr("aze", C, L, "јахшы") == "yaxşı"
        assert tr("aze", C, L, "йол") == "yol"  # й accepted as input variant

    def test_je_never_leaks(self) -> None:
        for tgt in (L, T):
            out = tr("aze", C, tgt, "Ајдын ЈАЗЫ ај")
            assert "ј" not in out and "Ј" not in out

    def test_latn_to_cyrl_uses_je(self) -> None:
        assert tr("aze", L, C, "yol") == "јол"
        assert tr("aze", L, C, "Yaxşı") == "Јахшы"
        assert "й" not in tr("aze", L, C, "ay, oyun, yuxu")

    def test_cyrl_to_cts(self) -> None:
        assert tr("aze", C, T, "Јол") == "Yol"
        assert tr("aze", C, T, "журнал") == "jurnal"  # ж = /ʒ/ = CTS j


class TestUyghur:
    @pytest.mark.parametrize("word", ["këyin", "kéyin", "Këyin"])
    def test_latin_e_with_diaeresis(self, word) -> None:
        """ë is the letter of the 2008 standard and of UD_Uyghur-UDT; it used to stay as it was."""
        assert tr("uig", L, A, word) == "كېيىن"
        assert tr("uig", L, C, word).lower() == "кейин"
        assert tr("uig", L, T, word).lower() == "kéyin"

    def test_cyrl_input_case(self) -> None:
        assert tr("uig", C, L, "Уйғур") == "Uyghur"
        assert tr("uig", C, L, "УЙҒУР") == "UYGHUR"
        assert tr("uig", C, L, "уйғур тили") == "uyghur tili"
        assert tr("uig", C, A, "Салам") == tr("uig", C, A, "салам")

    def test_latn_input_keeps_case(self) -> None:
        assert tr("uig", L, C, "Uyghur") == "Уйғур"
        assert tr("uig", L, C, "UYGHUR") == "УЙҒУР"
        assert tr("uig", L, T, "Shinjang") == "Şincañ"
        assert tr("uig", T, L, "Şincañ") == "Shinjang"

    def test_arabic_punctuation_out(self) -> None:
        assert tr("uig", A, L, "سالام، ياخشىمۇ؟") == "salam, yaxshimu?"
        assert tr("uig", A, C, "سالام؛") == "салам;"
        assert tr("uig", A, T, "سالام؟") == "salam?"

    def test_arabic_punctuation_in(self) -> None:
        assert tr("uig", L, A, "salam, yaxshimu?") == "سالام، ياخشىمۇ؟"
        assert tr("uig", C, A, "салам;") == "سالام؛"
        assert tr("uig", T, A, "salam?") == "سالام؟"


class TestTurkmen:
    @pytest.mark.parametrize("cyrl,latn", [
        ("ел", "ýel"),
        ("Ел", "Ýel"),
        ("поезд", "poýezd"),
        ("аеропорт", "aýeroport"),
        ("дүе", "düýe"),
        ("мен", "men"),
    ])
    def test_e_after_vowel(self, cyrl: str, latn: str) -> None:
        assert tr("tuk", C, L, cyrl) == latn

    def test_cts(self) -> None:
        assert tr("tuk", C, T, "ая") == "aya"
        assert tr("tuk", C, T, "юрт") == "yurt"
        assert tr("tuk", C, T, "ел") == "yel"


class TestCTSOutputAlphabet:
    _ALLOWED = CTS_ALPHABET | CTS_EXTENSIONS | {"'"}

    def test_alphabet_size(self) -> None:
        assert len(CTS_ALPHABET) == 68  # 34 letters x 2 cases

    @pytest.mark.parametrize(
        "key", sorted(k for k in TRANSLITERATION_TABLES if k.endswith("_to_CTS"))
    )
    def test_table_outputs_are_cts(self, key: str) -> None:
        for src, out in TRANSLITERATION_TABLES[key].items():
            for ch in out:
                assert ch in self._ALLOWED, (key, src, out)

    @pytest.mark.parametrize("lang,src,text", [
        ("tuk", C, "Юрт ая ёл ел Ялы"),
        ("bak", C, "ҡыҙ ҫу Ҙур Ҫәй"),
        ("azb", A, "سئوگی، گؤز ایل بیر آی ائو ئیش نه؟"),
        ("uzb", C, "Исҳоқ ўғил"),
        ("aze", C, "Јол жург"),
    ])
    def test_converted_text_is_cts(self, lang, src, text) -> None:
        out = tr(lang, src, T, text)
        for ch in out:
            assert ch in self._ALLOWED or not ch.isalpha(), (lang, out)

    def test_bashkir(self) -> None:
        assert tr("bak", C, T, "ҡыҙ") == "qız"
        assert tr("bak", C, T, "ҫу") == "su"

    def test_azb_vowels_kept(self) -> None:
        assert tr("azb", A, T, "سئوگی") == "sevgi"
        assert tr("azb", A, T, "گؤز") == "göz"
        assert tr("azb", A, T, "ایل") == "il"
        assert tr("azb", A, T, "بیر") == "bir"
        assert tr("azb", A, T, "آی") == "ay"
        assert tr("azb", A, T, "ائو") == "ev"
        assert tr("azb", A, T, "نه؟") == "nä?"


# ---------------------------------------------------------------------------
# Digraphs, ё and ю in the Common Turkic Alphabet
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("lang", "cyrl", "cts"), [
    # Nogai: аь оь уь нъ
    ("nog", "коьрди", "kördi"), ("nog", "куьтеди", "kütedi"), ("nog", "аьзир", "äzir"),
    ("nog", "Менинъ уьйим", "Meniñ üyim"), ("nog", "Уьш", "Üş"), ("nog", "ОЬЗЕН", "ÖZEN"),
    # Kumyk: digraphs; ё ю after consonants, at the beginning, after vowels
    ("kum", "гёрдю", "gördü"), ("kum", "ГЁРДЮ", "GÖRDÜ"), ("kum", "тюнегюн", "tünegün"),
    ("kum", "чыкъды", "çıqdı"), ("kum", "школгъа", "şkolğa"), ("kum", "гьали", "hali"),
    ("kum", "танга", "taña"), ("kum", "болунгъан", "bolunğan"), ("kum", "ГЮНГЕ", "GÜNGE"),
    ("kum", "гёрюнген", "görüngen"), ("kum", "эртенги", "ertengi"), ("kum", "денгиз", "deñiz"),
    ("kum", "генгеш", "geñeş"), ("kum", "Уьч", "Üç"), ("kum", "уьюм", "üyüm"),
    ("kum", "юрек", "yürek"), ("kum", "ёл", "yol"), ("kum", "ёкъ", "yoq"), ("kum", "къоюн", "qoyun"),
    # Karachay-Balkar: ё ю are plain vowels at the beginning, too
    ("krc", "кёрдю", "kördü"), ("krc", "юйюм", "üyüm"), ("krc", "Юч", "Üç"), ("krc", "ёзен", "özen"),
    ("krc", "джол", "col"), ("krc", "къоюн", "qoyun"), ("krc", "минъ", "miñ"), ("krc", "минг", "miñ"),
    # Crimean Tatar
    ("crh", "кёрди", "kördi"), ("crh", "тюн", "tün"),
])
def test_digraphs_and_yo_yu_to_cts(lang: str, cyrl: str, cts: str) -> None:
    assert tr(lang, C, T, cyrl) == cts


# ---------------------------------------------------------------------------
# Uzbek ng: ñ, or n + g
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("latn", "cyrl", "cts"), [
    # n + g: endings with g
    ("Oʻzbekistonga", "Ўзбекистонга", "Özbekistonga"),
    ("OʻZBEKISTONGA", "ЎЗБЕКИСТОНГА", "ÖZBEKİSTONGA"),
    ("menga", "менга", "menga"), ("qilingan", "қилинган", "qilingan"),
    ("insongacha", "инсонгача", "insongaça"), ("osongina", "осонгина", "osongina"),
    ("bugungi", "бугунги", "bugungi"), ("oldingi", "олдинги", "oldingi"),
    # n + g: loans
    ("Kongress", "Конгресс", "Kongress"), ("inglizcha", "инглизча", "inglizça"),
    ("Vashington", "Вашингтон", "Vaşington"), ("Shengen", "Шенген", "Şengen"),
    # ñ
    ("dengiz", "денгиз", "deñiz"), ("yangi", "янги", "yañi"), ("mening", "менинг", "meniñ"),
    ("koʻngil", "кўнгил", "köñil"), ("minglab", "минглаб", "miñlab"), ("anglash", "англаш", "añlaş"),
    ("kengash", "кенгаш", "keñaş"), ("KENGASHI", "КЕНГАШИ", "KEÑAŞİ"), ("singari", "сингари", "siñari"),
    ("oldingiz", "олдингиз", "oldiñiz"), ("kitobingizga", "китобингизга", "kitobiñizga"),
    # both in one word, and ñ + g
    ("yangilangan", "янгиланган", "yañilangan"), ("tongga", "тонгга", "toñga"),
    ("soʻnggi", "сўнгги", "söñgi"), ("qoʻngʻiroq", "қўнғироқ", "qönğiroq"),
])
def test_uzbek_ng_to_cts(latn: str, cyrl: str, cts: str) -> None:
    assert tr("uzb", L, T, latn) == cts
    assert tr("uzb", C, T, cyrl) == cts


@pytest.mark.parametrize(("latn", "cyrl"), [
    ("Özbekistonga", "Ўзбекистонга"), ("yangi", "янги"), ("kongress", "конгресс"),
])
def test_uzbek_ng_stays_between_latin_and_cyrillic(latn: str, cyrl: str) -> None:
    assert tr("uzb", L, C, latn) == cyrl
    assert tr("uzb", C, L, cyrl) == latn


# ---------------------------------------------------------------------------
# ӊ, ӈ and ҥ for the letter of the language
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("lang", "tgt", "text", "expected"), [
    ("kir", T, "жаӊы", "cañı"), ("kir", T, "ЖАӉЫ", "CAÑI"), ("kir", T, "жаӈы", "cañı"),
    ("tyv", T, "чаӊгыс", "çañgıs"), ("kaa", T, "жаӊа", "caña"), ("kaa", L, "жаӊа", "jańa"),
    ("kaz", L, "жаӊа", "jaña"), ("uig", T, "йеӊи", "yéñi"),
    # Sakha and Altai write ҥ
    ("sah", T, "саӊа", "saña"), ("sah", T, "саңа", "saña"), ("alt", T, "јаӊы", "cañı"),
])
def test_other_letters_for_ng(lang: str, tgt: Script, text: str, expected: str) -> None:
    assert tr(lang, C, tgt, text) == expected


def test_own_ng_letter() -> None:
    assert own_ng_letter("жаӊы ЖАӉЫ", "kir") == "жаңы ЖАҢЫ"
    assert own_ng_letter("саӊа", "sah") == "саҥа"
    assert own_ng_letter("янги", "uzb") == "янги"


def test_apertium_lookup_reads_other_ng_letters() -> None:
    from turkicnlp.processors.morphology import ApertiumMorphProcessor

    assert "жаңы" in ApertiumMorphProcessor(lang="kir")._lookup_variants("жаӊы")

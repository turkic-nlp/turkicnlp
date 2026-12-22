"""Tests for the Omnilingual ASR wrapper (no downloads: a fake model, and tiny random ones)."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import turkicnlp.asr as asr
from turkicnlp.asr import (
    OMNIASR_LANG_CODES,
    SpeechRecognizer,
    list_asr_languages,
    resolve_asr_language,
    split_audio,
)

# The language codes of the model that are relevant to the tests
_SUPPORTED = {
    "tur_Latn", "aze_Latn", "aze_Cyrl", "aze_Arab", "tuk_Latn", "tuk_Arab", "gag_Latn",
    "gag_Cyrl", "kaz_Cyrl", "kir_Cyrl", "tat_Cyrl", "bak_Cyrl", "crh_Cyrl", "kaa_Cyrl",
    "nog_Cyrl", "kum_Cyrl", "krc_Cyrl", "uzn_Latn", "uzb_Latn", "uzb_Cyrl", "uig_Arab",
    "uig_Cyrl", "sah_Cyrl", "alt_Cyrl", "kjh_Cyrl", "chv_Cyrl", "eng_Latn", "rus_Cyrl",
}


class _FakeProcessor:
    def __init__(self, langs):
        codes = ["auto", *(code.lower() for code in langs)]
        vocab = {token: i for i, token in enumerate(["a", "b", *(f"<|lang:{c}|>" for c in codes)])}
        self.tokenizer = SimpleNamespace(get_vocab=lambda: vocab)


class _FakeEngine:
    instances: list["_FakeEngine"] = []

    def __init__(self, repo, device, dtype):
        self.repo = repo
        self.device = device
        self.dtype = dtype
        self.calls: list[dict] = []
        self.outputs: list[str] | None = None
        _FakeEngine.instances.append(self)

    def transcribe(self, segments, lang, batch_size=2):
        assert all({"waveform", "sample_rate"} <= set(x) for x in segments)
        self.calls.append({"inp": segments, "lang": list(lang), "batch_size": batch_size})
        if self.outputs is not None:
            out, self.outputs = self.outputs[: len(segments)], self.outputs[len(segments):]
            return out
        return [f"seg{i}" for i in range(len(segments))]


@pytest.fixture
def fake_omniasr(monkeypatch):
    """Replace the model; ``set_langs`` changes the languages it has tokens for."""
    repos = {asr.resolve_model(f"omniASR_LLM_{size}") for size in ("300M", "1B")}
    cache = {}

    def set_langs(langs):
        cache.update({repo: _FakeProcessor(langs) for repo in repos})

    set_langs(_SUPPORTED)
    monkeypatch.setattr(asr, "_PROCESSOR_CACHE", cache)
    monkeypatch.setattr(asr, "_ENGINE_CACHE", {})
    monkeypatch.setattr(asr, "_Engine", _FakeEngine)
    monkeypatch.setattr(
        asr, "_resolve_device_and_dtype", lambda device, dtype: (device or "cpu", dtype, dtype)
    )
    _FakeEngine.instances.clear()
    return SimpleNamespace(set_langs=set_langs)


def _tone(seconds: float, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


# -- language resolution ----------------------------------------------------

def test_resolve_primary_scripts(fake_omniasr):
    assert resolve_asr_language("kaz") == ("kaz", "kaz_Cyrl", "Cyrl")
    assert resolve_asr_language("uzb") == ("uzb", "uzn_Latn", "Latn")
    assert resolve_asr_language("uzb", "Cyrl") == ("uzb", "uzb_Cyrl", "Cyrl")
    assert resolve_asr_language("azb") == ("azb", "aze_Arab", "Arab")
    # Model only has Cyrillic for Karakalpak and Crimean Tatar
    assert resolve_asr_language("kaa") == ("kaa", "kaa_Cyrl", "Cyrl")
    assert resolve_asr_language("crh") == ("crh", "crh_Cyrl", "Cyrl")


def test_resolve_explicit_omniasr_code(fake_omniasr):
    assert resolve_asr_language("uig_Cyrl") == ("uig", "uig_Cyrl", "Cyrl")


@pytest.mark.parametrize("code", ["eng", "rus", "deu", "eng_Latn", "rus_Cyrl"])
def test_non_turkic_languages_rejected(fake_omniasr, code):
    with pytest.raises(ValueError, match="not a"):
        resolve_asr_language(code)


@pytest.mark.parametrize("code", ["tyv", "klj", "ota", "otk"])
def test_turkic_languages_without_model_token(fake_omniasr, code):
    with pytest.raises(ValueError, match="not available"):
        resolve_asr_language(code)


def test_checks_model_supported_langs(fake_omniasr):
    # uzn_Latn missing from the model -> falls back to uzb_Latn
    fake_omniasr.set_langs(_SUPPORTED - {"uzn_Latn"})
    assert resolve_asr_language("uzb")[1] == "uzb_Latn"
    # code missing entirely -> clear error
    fake_omniasr.set_langs(_SUPPORTED - {"kjh_Cyrl"})
    with pytest.raises(ValueError, match="supported by the model"):
        resolve_asr_language("kjh")


def test_mapping_covers_twenty_languages_and_catalog():
    assert len(OMNIASR_LANG_CODES) == 20
    langs = list_asr_languages()
    assert langs["kaz"] == {"Cyrl": "kaz_Cyrl"}

    from turkicnlp.resources.registry import ModelRegistry

    catalog = ModelRegistry._load_packaged_catalog()
    for lang, scripts in OMNIASR_LANG_CODES.items():
        procs = [p for p in catalog[lang]["processors"].values() if "asr" in p]
        assert procs, lang
        code = procs[0]["asr"]["backends"]["omniasr"]["lang_code"]
        assert code in [c for cs in scripts.values() for c in cs]


def test_unknown_language_fails_at_construction():
    with pytest.raises(ValueError):
        SpeechRecognizer(lang="eng")


# -- audio segmentation -----------------------------------------------------

def test_split_short_audio_is_single_segment():
    assert split_audio(_tone(10), 16000, 30) == [(0, 160000)]


def test_split_long_audio_respects_limit_and_cuts_at_silence():
    sr = 16000
    wav = np.concatenate([_tone(27), np.zeros(sr, np.float32), _tone(40)])  # 68 s
    bounds = split_audio(wav, sr, max_seconds=30)
    assert bounds[0][0] == 0 and bounds[-1][1] == len(wav)
    assert all(b[0] == a[1] for a, b in zip(bounds, bounds[1:]))
    assert all((e - s) / sr <= 30 for s, e in bounds)
    assert 27 * sr <= bounds[0][1] <= 28 * sr  # cut inside the silent second


# -- transcription ----------------------------------------------------------

def test_transcribe_single_and_batch(fake_omniasr):
    rec = SpeechRecognizer(lang="kaz", batch_size=4)
    audio = {"array": _tone(3), "sampling_rate": 16000}
    assert rec.transcribe(audio) == "seg0"
    pipe = _FakeEngine.instances[0]
    assert pipe.repo == "hf-audio/omniasr-llm-1b-v2"
    assert pipe.device == "cpu" and pipe.dtype == "auto"
    assert pipe.calls[-1]["lang"] == ["kaz_Cyrl"] and pipe.calls[-1]["batch_size"] == 4

    out = rec.transcribe([audio, audio], lang=["kaz", "uzb"], batch_size=2)
    assert out == ["seg0", "seg1"]
    assert pipe.calls[-1]["lang"] == ["kaz_Cyrl", "uzn_Latn"]


def test_lang_list_length_must_match(fake_omniasr):
    rec = SpeechRecognizer()
    audio = {"waveform": _tone(1), "sample_rate": 16000}
    with pytest.raises(ValueError, match="one entry per input"):
        rec.transcribe([audio, audio], lang=["kaz"])


def test_output_transliterated_to_toolkit_script(fake_omniasr):
    rec = SpeechRecognizer(lang="kaa").load()
    rec._engine.outputs = ["Мен мектепке бардым"]
    res = rec.transcribe({"waveform": _tone(2), "sample_rate": 16000}, return_details=True)
    assert res.model_lang == "kaa_Cyrl" and res.script == "Latn"
    assert res.model_text == "Мен мектепке бардым"
    assert res.text == "Men mektepke bardım"

    # Requested script overrides the default
    rec._engine.outputs = ["Мен мектепке бардым"]
    assert rec.transcribe({"waveform": _tone(2), "sample_rate": 16000}, script="Cyrl") == (
        "Мен мектепке бардым"
    )


def test_long_audio_is_segmented_and_joined(fake_omniasr):
    sr = 8000
    rec = SpeechRecognizer(lang="tur", max_segment_seconds=30)
    res = rec.transcribe(_tone(70, sr), sample_rate=sr, return_details=True)
    assert [s.text for s in res.segments] == ["seg0", "seg1", "seg2"]
    assert res.text == "seg0 seg1 seg2"
    assert res.segments[0].start == 0.0 and res.segments[-1].end == pytest.approx(70.0)
    call = _FakeEngine.instances[0].calls[-1]
    assert call["lang"] == ["tur_Latn"] * 3
    assert all(len(x["waveform"]) <= 30 * sr for x in call["inp"])


def test_stereo_and_file_input(fake_omniasr, tmp_path):
    sf = pytest.importorskip("soundfile")
    stereo = np.stack([_tone(2), _tone(2)], axis=1)
    path = tmp_path / "speech.wav"
    sf.write(path, stereo, 16000)
    rec = SpeechRecognizer(lang="tat")
    assert rec.transcribe(str(path)) == "seg0"
    sent = _FakeEngine.instances[0].calls[-1]["inp"][0]
    assert sent["waveform"].ndim == 1 and sent["sample_rate"] == 16000
    assert rec.transcribe(path.read_bytes()) == "seg0"


def test_model_shared_between_recognizers(fake_omniasr):
    a = SpeechRecognizer(lang="kaz").load()
    b = SpeechRecognizer(lang="tur").load()
    assert a._engine is b._engine
    assert len(_FakeEngine.instances) == 1


def test_old_transformers_message(monkeypatch):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    monkeypatch.setattr(asr, "_PROCESSOR_CACHE", {})
    monkeypatch.setattr(asr, "_ENGINE_CACHE", {})
    monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
    assert transformers
    with pytest.raises(ImportError, match=r"5\.24"):
        resolve_asr_language("kaz")


@pytest.mark.parametrize("card, repo", [
    ("omniASR_LLM_1B", "hf-audio/omniasr-llm-1b-v2"),
    ("omniASR_LLM_7B_v2", "hf-audio/omniasr-llm-7b-v2"),
    ("omniASR_CTC_300M", "hf-audio/omniasr-ctc-300m-v2"),
    ("someone/own-omniasr", "someone/own-omniasr"),
])
def test_model_names(card, repo):
    assert asr.resolve_model(card) == repo


def test_unknown_model_fails_at_construction():
    with pytest.raises(ValueError, match="Unknown speech recognition model"):
        SpeechRecognizer(model_card="omniASR_LLM_2B")


# -- the real model classes, tiny and with random weights --------------------

@pytest.mark.parametrize("rate", [8000, 11025, 22050, 44100, 48000])
def test_resample(rate):
    pytest.importorskip("torch")
    out = asr.resample(_tone(2, rate), rate)
    assert out.dtype == np.float32 and len(out) == 32000
    assert np.abs(out - _tone(2))[200:-200].max() < 0.002


def _tiny_model(folder, kind):
    """Save a model with the layout of the published ones."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="5.24")
    from tokenizers import Tokenizer, decoders, models

    pieces = ["<s>", "<pad>", "</s>", "<unk>", " ", *"абвгдежз"]
    tok = Tokenizer(models.Unigram([(p, -1.0) for p in pieces], unk_id=3))
    tok.decoder = decoders.Fuse()
    cls = transformers.TokenizersBackend if kind == "llm" else transformers.ParakeetTokenizer
    tokenizer = cls(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
        pad_token="<pad>", padding_side="left" if kind == "llm" else "right",
        clean_up_tokenization_spaces=False,
    )
    kernel, stride = [10, 3, 3, 3, 3, 2, 2], [5, 2, 2, 2, 2, 2, 2]
    audio = {
        "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
        "intermediate_size": 16, "conv_dim": [8] * 7, "conv_kernel": kernel,
        "conv_stride": stride, "num_conv_pos_embeddings": 16, "num_conv_pos_embedding_groups": 4,
    }
    extractor = transformers.OmniASRFeatureExtractor()
    torch.manual_seed(0)
    if kind == "ctc":
        tokenizer.init_kwargs.update(padding=True, return_tensors="pt")
        config = transformers.OmniASRCTCConfig(
            audio_config=audio, vocab_size=len(pieces), pad_token_id=1
        )
        model = transformers.OmniASRForCTC(config)
        processor = transformers.OmniASRCTCProcessor(extractor, tokenizer)
    else:
        langs = [f"<|lang:{c}|>" for c in ("auto", "kaz_cyrl", "tur_latn")]
        extra = ["<extra_id_0>", "<extra_id_1>", *langs]
        tokenizer.add_special_tokens({"extra_special_tokens": extra})
        tokenizer.init_kwargs.update(padding=True, return_tensors="pt")
        size = len(pieces) + len(extra)
        config = transformers.OmniASRConfig(
            audio_config=audio,
            text_config=transformers.LlamaConfig(
                vocab_size=size, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=2,
            ),
            bos_token_id=0, pad_token_id=1, eos_token_id=2, audio_token_id=len(pieces) + 1,
        )
        model = transformers.OmniASRForConditionalGeneration(config)
        model.generation_config.suppress_tokens = [0, 1, *range(len(pieces), size)]
        template = (
            "{%- for message in messages -%}{%- set ns = namespace(language='auto') -%}"
            "{%- for item in message['content'] -%}"
            "{%- if item['type'] == 'audio' -%}<extra_id_1>"
            "{%- elif item['type'] == 'language' -%}{%- set ns.language = item['language'] -%}"
            "{%- endif -%}{%- endfor -%}<extra_id_0><|lang:{{ ns.language }}|><s>{%- endfor -%}"
        )
        processor = transformers.OmniASRProcessor(
            extractor, tokenizer, chat_template=template, conv_kernel=kernel, conv_stride=stride
        )
    model.save_pretrained(folder)
    processor.save_pretrained(folder)
    return str(folder)


@pytest.mark.parametrize("kind", ["llm", "ctc"])
@pytest.mark.parametrize("dtype", ["auto", "float32"])
def test_real_model_classes(tmp_path, monkeypatch, kind, dtype):
    folder = _tiny_model(tmp_path, kind)
    monkeypatch.setattr(asr, "_PROCESSOR_CACHE", {})
    monkeypatch.setattr(asr, "_ENGINE_CACHE", {})
    assert asr.omniasr_supported_langs(folder) == (
        {"kaz_cyrl", "tur_latn"} if kind == "llm" else None
    )
    rec = SpeechRecognizer(model_card=folder, device="cpu", dtype=dtype, max_segment_seconds=2)
    rng = np.random.default_rng(0)
    audio = [
        {"array": rng.normal(0, 0.1, int(seconds * rate)).astype(np.float32),
         "sampling_rate": rate}
        for seconds, rate in ((3, 16000), (1, 8000), (0.01, 44100))
    ]
    results = rec.transcribe(audio, lang=["kaz", "tur", None], batch_size=2, return_details=True)
    assert [len(r.segments) for r in results] == [2, 1, 1]
    assert [r.model_lang for r in results] == ["kaz_Cyrl", "tur_Latn", None]
    assert results[0].model_text and "<" not in "".join(r.model_text for r in results)
    if kind == "llm":
        with pytest.raises(ValueError, match="supported by the model"):
            rec.transcribe(audio[0], lang="uzb")


@pytest.mark.parametrize("kind", ["llm", "ctc"])
def test_batching_does_not_change_the_text(tmp_path, monkeypatch, kind):
    folder = _tiny_model(tmp_path, kind)
    monkeypatch.setattr(asr, "_PROCESSOR_CACHE", {})
    monkeypatch.setattr(asr, "_ENGINE_CACHE", {})
    rec = SpeechRecognizer("kaz", model_card=folder, device="cpu", dtype="float32")
    rng = np.random.default_rng(1)
    audio = [{"array": rng.normal(0, 0.1, n).astype(np.float32), "sampling_rate": 16000}
             for n in (16000, 24000, 9000)]
    assert rec.transcribe(audio, batch_size=3) == rec.transcribe(audio, batch_size=1)


# -- pipeline integration ---------------------------------------------------

def test_pipeline_from_audio(fake_omniasr):
    import turkicnlp

    nlp = turkicnlp.Pipeline("kaz", processors=["asr", "tokenize"], tokenize_backend="rule",
                             asr_model_card="omniASR_LLM_300M")
    rec = nlp._get_asr().load()
    rec._engine.outputs = ["Мен мектепке бардым."]
    doc = nlp.from_audio({"waveform": _tone(2), "sample_rate": 16000})
    assert doc.text == "Мен мектепке бардым."
    assert [w.text for w in doc.words] == ["Мен", "мектепке", "бардым", "."]
    assert doc.audio_segments == [{"start": 0.0, "end": 2.0, "text": "Мен мектепке бардым."}]
    assert doc._processor_log[0] == "asr:omniasr:omniASR_LLM_300M:kaz_Cyrl"
    assert rec._engine.repo == "hf-audio/omniasr-llm-300m-v2"


def test_download_skips_asr_backend():
    from turkicnlp.resources.downloader import download

    download("kaz", processors=["asr"])  # nothing to fetch, must not raise


def test_missing_audio_file_has_clear_error(fake_omniasr):
    with pytest.raises(FileNotFoundError, match="Audio file not found"):
        SpeechRecognizer(lang="kaz").transcribe("does_not_exist.wav")


def test_options_reach_the_model(fake_omniasr):
    rec = SpeechRecognizer(lang="kaz", device="cuda", low_memory=False, dtype="float32").load()
    assert rec._engine.device == "cuda" and rec._engine.dtype == "float32"


def test_uzbek_default_output_uses_new_letters(fake_omniasr):
    rec = SpeechRecognizer(lang="uzb").load()
    raw = "O'zbekiston shahar choy g'oz Is'hoq"
    rec._engine.outputs = [raw]
    result = rec.transcribe({"waveform": _tone(1), "sample_rate": 16000}, return_details=True)
    assert result.text == "Özbekiston şahar çoy ğoz Ishoq"
    assert result.segments[0].text == result.text
    assert result.model_text == raw

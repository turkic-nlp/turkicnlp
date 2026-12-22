# Speech recognition (Omnilingual ASR)

[← Documentation](README.md)

`SpeechRecognizer` wraps Meta's [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) models
([`omniASR_LLM_1B`](https://huggingface.co/facebook/omniASR-LLM-1B) by default) behind TurkicNLP conventions:

- languages are given as TurkicNLP ISO 639-3 codes (`kaz`, `uzb`, …) and mapped to Omnilingual codes (`kaz_Cyrl`, `uzn_Latn`, …);
- only the 20 Turkic languages below are accepted; each code is checked against the model's `supported_langs`,
  and non-Turkic languages (`eng`, `rus`, …) are rejected;
- transcripts are returned in the language's primary TurkicNLP script (or the one you request), using the toolkit's
  transliterator where the model writes another script;
- recordings longer than the model's 40-second limit are split at pauses and the pieces are transcribed and joined;
- the model is loaded once and shared by all languages; by default it is loaded memory-mapped in bfloat16 (≈ 6 GB RAM).

Requires the [speech + text environment](installation.md#speech--text-environment). The model weights are downloaded on first use
(9.1 GB for `omniASR_LLM_1B`) and cached in `~/.cache/fairseq2/assets/`.

## Transcribe audio files

```python
import turkicnlp

asr = turkicnlp.SpeechRecognizer(
    model_card="omniASR_LLM_1B",   # default; see the model table below
    device="cpu",                  # default: "cuda" if available, else "cpu"
    dtype="bfloat16",              # default ("auto"): bfloat16, or float16 on Apple "mps"
    low_memory=True,               # default: memory-map the checkpoint while loading
)

files = ["asr_samples/kaz_sample.wav", "asr_samples/tur_sample.wav"]
texts = asr.transcribe(files, lang=["kaz", "tur"], batch_size=2)
print(texts)
# ['мен бүгін мектепке бардым алматы қазақстанның ең үлкен қаласы',
#  "bugün hava çok güzel ali dün ankara'ya gitti"]
```

The interface mirrors Omnilingual ASR's `ASRInferencePipeline.transcribe(audio_files, lang=..., batch_size=...)`;
`lang` is one code for all inputs or a list with one code per input. A single input returns a string, a list returns a list.

## Segments, details and output script

```python
res = asr.transcribe("asr_samples/kaz_sample.wav", lang="kaz", return_details=True)
print(res.lang, res.model_lang, res.script)   # kaz kaz_Cyrl Cyrl
print(res.text)
for seg in res.segments:                      # time-aligned pieces (long audio is split at pauses)
    print(f"[{seg.start:.2f}-{seg.end:.2f}] {seg.text}")

# Ask for another script: Kazakh in the 2021 Latin alphabet
print(asr.transcribe("asr_samples/kaz_sample.wav", lang="kaz", script="Latn"))
# men bügın mektepke bardym almaty qazaqstannyñ eñ ülken qalasy

# The model writes Karakalpak and Crimean Tatar in Cyrillic; TurkicNLP returns their primary Latin script
res = asr.transcribe("kaa_audio.wav", lang="kaa", return_details=True)
print(res.model_text)   # Cyrillic, as produced by the model
print(res.text)         # Latin (2016 Karakalpak alphabet)
```

## Other input types

```python
import soundfile as sf

wav, sr = sf.read("asr_samples/tur_sample.wav")
asr.transcribe(wav, lang="tur", sample_rate=sr)                         # waveform array
asr.transcribe({"waveform": wav, "sample_rate": sr}, lang="tur")        # dict
asr.transcribe(open("asr_samples/tur_sample.wav", "rb").read(), lang="tur")   # encoded bytes

# Hugging Face datasets audio columns work directly
# from datasets import load_dataset
# ds = load_dataset(..., split="test")
# asr.transcribe(list(ds["audio"][:8]), lang="kir", batch_size=4)
```

Stereo audio is converted to mono and resampled to 16 kHz automatically.

## Speech → text → analysis

```python
nlp = turkicnlp.Pipeline(
    "kaz",
    processors=["asr", "tokenize", "pos", "lemma", "depparse"],
    asr_model_card="omniASR_LLM_1B",   # asr_* options configure the recognizer
    asr_device="cpu",                  # also: asr_dtype, asr_batch_size, asr_max_segment_seconds
)
doc = nlp.from_audio("asr_samples/kaz_sample.wav")
print(doc.text)
print(doc.audio_segments)              # [{'start': 0.0, 'end': 4.86, 'text': '...'}]
for w in doc.words:
    print(w.text, w.upos, w.lemma, w.head, w.deprel)
```

Omnilingual ASR outputs lowercase text without punctuation, so tagging and parsing quality on transcripts can be lower
than on edited text.

## Command line

```bash
python run_asr.py asr_samples/kaz_sample.wav asr_samples/tur_sample.wav --lang kaz tur --device cpu
python run_asr.py lecture.wav --lang tat --model omniASR_LLM_300M      # smaller model
python run_asr.py interview.wav --lang uzb --script Cyrl --analyze      # + tokenize/POS/depparse
```

`asr_samples/` contains two short synthetic test recordings (Kazakh and Turkish).

## Models and memory

Any Omnilingual ASR model card can be passed as `model_card`:

| Model card | Checkpoint | Notes |
|---|---|---|
| `omniASR_LLM_300M` | 6.5 GB | smallest LLM model |
| `omniASR_LLM_1B` (default) | 9.1 GB | ≈ 6 GB RAM with low-memory loading (tested on a 16 GB MacBook) |
| `omniASR_LLM_3B` | 17.5 GB | GPU recommended |
| `omniASR_LLM_7B` | 31.2 GB | best quality; GPU required in practice |
| `omniASR_CTC_300M` / `_1B` / `_3B` | 1.3 / 3.9 / 12.3 GB | faster, no language conditioning (the language code is ignored) |

If the process is killed for lack of memory, keep `low_memory=True` and `dtype="bfloat16"` (the defaults) or use a smaller model.
`dtype="float32"` doubles the memory needed.

## Supported languages

| Language | Code | Omnilingual code(s) | Output script |
|---|---|---|---|
| Turkish | `tur` | `tur_Latn` | Latin |
| Azerbaijani | `aze` | `aze_Latn`, `aze_Cyrl` | Latin |
| South Azerbaijani | `azb` | `aze_Arab` | Perso-Arabic |
| Turkmen | `tuk` | `tuk_Latn` | Latin |
| Gagauz | `gag` | `gag_Latn` | Latin |
| Kazakh | `kaz` | `kaz_Cyrl` | Cyrillic (Latin via transliteration) |
| Kyrgyz | `kir` | `kir_Cyrl` | Cyrillic |
| Tatar | `tat` | `tat_Cyrl` | Cyrillic (Latin via transliteration) |
| Bashkir | `bak` | `bak_Cyrl` | Cyrillic |
| Crimean Tatar | `crh` | `crh_Cyrl` | Latin (transliterated) |
| Karakalpak | `kaa` | `kaa_Cyrl` | Latin (transliterated) |
| Nogai | `nog` | `nog_Cyrl` | Cyrillic |
| Kumyk | `kum` | `kum_Cyrl` | Cyrillic |
| Karachay-Balkar | `krc` | `krc_Cyrl` | Cyrillic |
| Uzbek | `uzb` | `uzn_Latn`, `uzb_Cyrl` | Latin |
| Uyghur | `uig` | `uig_Arab`, `uig_Cyrl` | Perso-Arabic |
| Sakha | `sah` | `sah_Cyrl` | Cyrillic |
| Altai | `alt` | `alt_Cyrl` | Cyrillic |
| Khakas | `kjh` | `kjh_Cyrl` | Cyrillic |
| Chuvash | `chv` | `chv_Cyrl` | Cyrillic |

Not available: Tuvan, Khalaj, Ottoman Turkish and Old Turkic (no Omnilingual language code).
`turkicnlp.list_asr_languages(check_model=True)` lists the codes supported by the installed model.

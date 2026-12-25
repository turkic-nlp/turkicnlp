"""Turkic speech recognition with TurkicNLP (Omnilingual ASR).

Usage:
    python examples/transcribe_audio.py AUDIO [AUDIO ...] --lang kaz [--model omniASR_LLM_1B] [--device cpu]
    python examples/transcribe_audio.py kaz.wav uzb.flac --lang kaz uzb --analyze
"""

from __future__ import annotations

import argparse

import turkicnlp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", nargs="+", help="Audio files (wav, flac, mp3, ...)")
    parser.add_argument("--lang", nargs="+", required=True,
                        help="TurkicNLP language code(s): one for all files or one per file")
    parser.add_argument("--model", default="omniASR_LLM_1B", help="Omnilingual ASR model")
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    parser.add_argument("--script", default=None, help="Output script (Latn, Cyrl, Arab)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--dtype", default="auto",
                        help="auto (bfloat16; float16 on mps), float32, float16, bfloat16")
    parser.add_argument("--analyze", action="store_true",
                        help="Also run tokenize/POS/depparse on each transcript")
    args = parser.parse_args()

    langs = args.lang if len(args.lang) > 1 else args.lang * len(args.audio)
    if len(langs) != len(args.audio):
        parser.error("--lang needs one code or one code per audio file")

    asr = turkicnlp.SpeechRecognizer(model_card=args.model, device=args.device,
                                     script=args.script, batch_size=args.batch_size,
                                     dtype=args.dtype)
    results = asr.transcribe(args.audio, lang=langs, return_details=True)

    for path, res in zip(args.audio, results):
        print(f"\n== {path} [{res.lang} -> {res.model_lang}, {res.script}]")
        for seg in res.segments:
            print(f"  [{seg.start:7.2f}-{seg.end:7.2f}] {seg.text}")
        if args.analyze and res.text:
            nlp = turkicnlp.Pipeline(res.lang, processors=["tokenize", "pos", "depparse"])
            doc = nlp(res.text)
            for w in doc.words:
                print(f"    {w.text}\t{w.upos}\t{w.head}\t{w.deprel}")


if __name__ == "__main__":
    main()

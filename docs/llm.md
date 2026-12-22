# LLM backend

[← Documentation](README.md)

For a local model with vLLM or Ollama, OpenAI, Claude, or a Hugging Face model.

Five processors (six backends) can use a large language model, for **all 24 languages** — including
languages without any trained model, such as Khakas, Tuvan or Nogai. The toolkit sends the request, so you
only say *which* LLM to use: a server URL plus an API key, or a local Hugging Face model id. The OpenAI-style
API is spoken by OpenAI, Azure OpenAI, vLLM, Ollama, llama.cpp, LM Studio, OpenRouter and others; Claude is
supported through Anthropic's OpenAI-compatible endpoint. No extra package is needed for the API case.

| Backend | What the LLM does | Writes |
|---|---|---|
| `morph=llm` | lemma, UPOS and UD features for every token | `word.lemma/upos/feats` |
| `morph=apertium_llm` | Apertium analyses as usual; for ambiguous words the LLM **chooses** one of the transducer's readings (it cannot invent an analysis); a configured `apertium_tagger_cmd` still decides first, and all sentences go to the LLM as one parallel batch | `word.lemma/upos/feats` |
| `ner=llm` | entity spans over the toolkit's tokens (labels: `ner_labels=["PER", "LOC", "ORG"]`) | `word.ner`, `sentence.entities` |
| `translate=llm` | translation into `translate_tgt_lang` (ISO code or language name) | `sentence.translation`, `doc.translation` |
| `sentiment=llm` | `positive` / `negative` / `neutral` (or `sentiment_labels=[...]`) | `sentence.sentiment` |
| `spellcheck=llm` | spelling correction; answers that rewrite >30% of a sentence are rejected | `sentence.correction`, `sentence.corrections`, `doc.corrected_text` |

## 1. Local model with vLLM (GPU server)

Start an OpenAI-compatible server with a small model (Linux + NVIDIA GPU; install vLLM in its own
environment, `pip install vllm`):

```bash
bash scripts/start_vllm_server.sh                                   # Qwen/Qwen2.5-1.5B-Instruct on :8000
MODEL=Qwen/Qwen3-8B PORT=8001 bash scripts/start_vllm_server.sh     # another model / port
GPUS=0,1 TP=2 MODEL=Qwen/Qwen3-32B bash scripts/start_vllm_server.sh # two GPUs
```

Then use it from TurkicNLP (from another machine, replace `localhost` with the server name):

```python
import turkicnlp

nlp = turkicnlp.Pipeline(
    "kaz",
    processors=["tokenize", "morph", "ner", "sentiment", "spellcheck", "translate"],
    morph_backend="llm", ner_backend="llm", sentiment_backend="llm", translate_backend="llm",
    translate_tgt_lang="eng",
    llm_model="Qwen/Qwen2.5-1.5B-Instruct",       # the model the server was started with
    llm_base_url="http://localhost:8000/v1",
    llm_api_key="turkicnlp-local",                # API_KEY of start_vllm_server.sh
)
doc = nlp("Қасым-Жомарт Тоқаев кеше Астанада шетелдік инвесторлармен кездесті.")

for w in doc.words:
    print(w.text, w.lemma, w.upos, w.feats)
print(doc.entities, doc.sentences[0].sentiment, doc.corrected_text, doc.translation)
```

Without a GPU (e.g. on a Mac) use [Ollama](https://ollama.com) the same way:
`ollama pull qwen2.5:7b`, then `llm_model="qwen2.5:7b", llm_base_url="http://localhost:11434/v1", llm_api_key="ollama"`.

## 2. OpenAI

```python
import os, turkicnlp

os.environ["OPENAI_API_KEY"] = "sk-..."           # or pass llm_api_key="sk-..."

nlp = turkicnlp.Pipeline(
    "uzb",
    processors=["tokenize", "ner", "translate"],
    ner_backend="llm", translate_backend="llm", translate_tgt_lang="deu",
    llm_model="gpt-4.1-mini",                     # any chat model of your account
)                                                  # llm_base_url defaults to https://api.openai.com/v1
doc = nlp("Shavkat Mirziyoyev Toshkentda yangi maktabni ochdi.")
print(doc.entities, doc.translation)
```

## 3. Claude (Anthropic)

```python
import os, turkicnlp

os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..."    # or pass llm_api_key="sk-ant-..."

nlp = turkicnlp.Pipeline(
    "tyv",
    processors=["tokenize", "morph", "spellcheck"],
    morph_backend="llm",
    llm_provider="anthropic",                     # https://api.anthropic.com/v1, key from ANTHROPIC_API_KEY
    llm_model="claude-sonnet-4-6",
)
doc = nlp("Мен бөгүн школага бардым.")
print([(w.text, w.lemma, w.upos, w.feats) for w in doc.words], doc.corrected_text)
```

Model names change; use any model your account offers. With `llm_provider="anthropic"` no `temperature`
is sent, because recent Claude models only accept the default.

## 4. Hugging Face model in-process (no server)

```python
nlp = turkicnlp.Pipeline("tur", processors=["tokenize", "ner"], ner_backend="llm",
                         llm_provider="hf", llm_model="Qwen/Qwen2.5-1.5B-Instruct")
```

Needs `pip install "turkicnlp[transformers]"`; requests run one at a time, so this is for small models and
small amounts of text. For anything larger, serve the model with vLLM.

## Example run

`examples/llm_backend_demo.py` runs all LLM backends on one text (`--backend vllm | ollama | openai | claude | hf`):

```text
$ python examples/llm_backend_demo.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --lang kaz

Model: Qwen/Qwen2.5-1.5B-Instruct (hf)
Text:  Қасым-Жомарт Тоқаев кеше Астанада шетелдік инвесторлармен кездесті. Бұл кездесу өте пайдалы болды.

Morphology:
  Қасым-Жомарт
  Тоқаев
  кеше
  Астанада
  шетелдік
  инвесторлармен
  кездесті
  .
  Бұл                    бұл                DET    Case=Gen|Definite=Def|Num=One
  кездесу                кездесу            NOUN   Case=Acc|Gender=Fem|Number=Sing|PronType=Dem
  өте                    өте                ADP    Case=Loc
  пайдалы                пайда              NOUN   Case=Acc|Gender=Masc|Number=Sing|PronType=Dem
  болды                  болды              VERB   Aspect=Perf|Mood=Ind|Number=Sing|Person=3|Polarity=Pos|Tense=Pres|VerbForm=Fin
  .                      .                  PUNCT  _

Entities:    [('Қасым-Жомарт Тоқаев', 'PER'), ('Астанада', 'LOC'), ('инвесторлармен', 'ORG')]
Sentiment:   ['positive', 'positive']
Spelling:    Қазым-Жомарт Тоқаев кеше Астанада шетелдік инвесторлармен кездесті. Бұл кездесу өте пайдалы болды. [('Қасым-Жомарт', 'Қазым-Жомарт')]
Translation: Kasym-Jomart Tokayev metalled in Astana to meet investors. It is very useful.

Provenance:  ['tokenize:stanza', 'spellcheck:llm(Qwen/Qwen2.5-1.5B-Instruct, spellcheck/v1)',
              'morph:llm(Qwen/Qwen2.5-1.5B-Instruct, morph/v2)[1 failed]', 'ner:llm(Qwen/Qwen2.5-1.5B-Instruct, ner/v1)',
              'sentiment:llm(Qwen/Qwen2.5-1.5B-Instruct, sentiment/v1)', 'translate:llm(Qwen/Qwen2.5-1.5B-Instruct, translate/v1)']
Time: 274.7s
```

This run used a 1.5B-parameter model on a laptop, which shows both how the backend works and why the model
matters:

* **Validated output.** For the first sentence the model's morphology answer did not cover the tokens, even
  after a retry with feedback, so those fields stay empty and the log says `[1 failed]` — the toolkit does not
  write shifted or invented analyses. With `morph_on_error="raise"` it would stop instead.
* **Spelling guard.** Word changes that are not spelling fixes (rewritten suffixes, added words) are reverted;
  a plausible-looking one-letter change such as *Қасым → Қазым* still gets through, which is a model error.
* **Quality.** Lemmas, features, the *ORG* label and "metalled" are wrong: a 1.5B model is enough to test the
  set-up, not for Kazakh analysis. Use a larger model (e.g. Qwen3-32B on vLLM, GPT or Claude) for real work,
  and evaluate it on your language first.

## How it works and where the prompt is

Each LLM backend is an ordinary pipeline processor. It fills its prompt template — one versioned file per
task in `turkicnlp/resources/prompts/*.json` — with the language, script, the toolkit's tokens and a few
examples, asks the model for JSON, validates the answer (and asks once more if it is unusable) and writes
the normal `Document` fields. `doc._processor_log` records model and prompt version, e.g.
`ner:llm(Qwen/Qwen2.5-1.5B-Instruct, ner/v1)`. Replace a prompt with `ner_prompt_file="my_ner.json"` (in a template only `{name}` placeholders of
known variables are filled; other braces, e.g. a JSON example, are left as written) or
add examples with `ner_examples=[{"vars": {"tokens": [...]}, "answer": {...}}]`.

**Settings** (`llm_*` applies to all LLM processors; `<processor>_llm_*` overrides one of them, e.g.
`ner_llm_model="gpt-4.1"`):

| Option | Default | |
|---|---|---|
| `llm_model` | env `TURKICNLP_LLM_MODEL` | model name / Hugging Face id |
| `llm_base_url` | env `TURKICNLP_LLM_BASE_URL`, else `https://api.openai.com/v1` | e.g. `http://localhost:8000/v1` (vLLM), `http://localhost:11434/v1` (Ollama) |
| `llm_api_key` | env `TURKICNLP_LLM_API_KEY`; `OPENAI_API_KEY` only when `llm_base_url` is `api.openai.com`; `ANTHROPIC_API_KEY` for `anthropic` | sent as `Authorization: Bearer …`; masked in `repr(LLMConfig)` (as are header values) |
| `llm_provider` | `openai` | `anthropic` (Claude), `hf` (local `transformers` model) |
| `llm_headers`, `llm_extra_body` | – | extra HTTP headers (e.g. Azure `api-key`) / request fields |
| `llm_temperature`, `llm_max_tokens` | 0.0, 2048 | `llm_temperature=None` sends no temperature |
| `llm_timeout`, `llm_max_retries`, `llm_max_workers` | 120 s, 3, 4 | parallel requests per document; `Retry-After` waits are capped at 60 s |
| `llm_json_mode` | `auto` | JSON schema → JSON object → plain prompt, stepping down only when the server answers that the `response_format` is unsupported |
| `llm_cache`, `llm_cache_dir` | on, `~/.turkicnlp/llm_cache.sqlite` | identical requests are answered from the cache; only answers that passed validation are stored; an unwritable cache location disables the cache with a warning |
| `<processor>_on_error` | `warn` | `raise` to stop on unusable answers (an unusable answer — invalid JSON, an HTML error page, a dropped connection — only affects its own sentence) |
| `translate_tgt_lang`, `translate_tgt_script` | `eng` | target as code (`uzb`), code with script (`uzb_Cyrl`) or name; the prompt names the script, e.g. "Uzbek (Cyrillic script)" |
| `llm_client` | – | pass one `turkicnlp.LLMClient` object to share it |

Free-form questions with the toolkit's analyses as context:

```python
doc = turkicnlp.Pipeline("kaz", processors=["tokenize", "morph"])("Мен кеше мектепке бардым.")
print(turkicnlp.llm.ask("Explain the verb form in this sentence.", doc=doc,
                        llm_provider="anthropic", llm_model="claude-sonnet-4-6"))
```

The context sent with the question is limited to `max_words=400` words (`ask(..., max_words=...)`).

> LLM quality differs strongly between languages (good for Turkish, Kazakh, Uzbek, Azerbaijani; often weak
> for Khakas, Tuvan, Nogai or Kumyk). Evaluate a model for your language before relying on it, and remember
> that the text is sent to the server you configure.

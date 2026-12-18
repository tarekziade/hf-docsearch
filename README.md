# hf-docs (experimental)

An `hf` CLI extension that lets coding agents **search and read huggingface.co/docs and the Hub**
from the shell, for the library versions installed in the project they are working on.

```bash
hf extensions install tarekziade/hf-docs
hf docs search "lora qwen sft"
hf docs read trl/sft_trainer#train-adapters-with-peft
```

## Why

Agents answer Hugging Face API questions from memory, and these APIs move fast. When an agent
does go to the docs, it has to know which library's `llms.txt` to open, guess page URLs, and
read pages through a fetch tool that may summarize them (the summary can invent API or
checkpoint names that are not on the page) or cut them off.

`hf docs` turns that into two commands, modelled on `hf papers search` / `hf papers read`:

- **One query covers every library and the Hub.** `search` covers the docs of every HF library
  installed in the project, plus the Hub docs, models and papers (datasets and Spaces with
  `--scope`). The agent doesn't need to know which library holds the answer.
- **Results are pointers, reads are exact.** `search` returns ranked section ids. `read`
  returns the section's Markdown byte for byte, never a summary.
- **It uses the versions you have installed.** It finds the project's environment (`$VIRTUAL_ENV`,
  `./.venv`, … walking up from the current folder) and reads the installed versions from its
  `*.dist-info` directories. It never relies on `hf`'s own interpreter, which runs in an
  isolated environment. With `transformers==5.27.0` installed you get the v5.27.0 docs, and
  every result shows its version.
- **It never hides what's missing.** Every list says `showing 1–5 of 37`. Results that match
  only some terms are labelled `(partial: no 'qwen3.8')`, every cut says where it cut and how
  to continue, and a miss says so with suggestions instead of returning an empty list.
- **Output fits in one tool call.** It's compact by default, with `--max-chars` as a hard
  budget and `--json` for scripts.

## Examples

```console
$ hf docs search "lora qwen sft" -n 4 --hub-limit 2
trl 1.20.0 · peft 0.22.0 · transformers 5.27.0 · hub   (detected from ./.venv)

 1 trl/peft_integration#with-lora   [trl 1.20.0]  364 B
   § PEFT with different trainers > Supervised Fine-Tuning (SFT) > With LoRA
   With LoRA python trl/scripts/sft.py \ --model_name_or_path Qwen/Qwen2-0.5B \ --dataset_name…
 2 trl/peft_integration#python-example   [trl 1.20.0]  736 B
   § PEFT with different trainers > Supervised Fine-Tuning (SFT) > Python example
   …base rate for LoRA ... ) Create trainer with PEFT config trainer = SFTTrainer( model="Qwen/Qwen2-0.5B", can pass…
 3 trl/lora_without_regret#supervised-fine-tuning-sft   [trl 1.20.0]  3.2 KB
   § Examples with TRL > Supervised Fine-Tuning (SFT)
   …lora_r 256 \ --lora_alpha 16 \ --lora_target_modules all-linear \ --output_dir Qwen2.5-3B-OpenThoughts-LoRA…
 4 trl/sft_trainer#train-adapters-with-peft   [trl 1.20.0]  1.3 KB
   § Customization > Train adapters with PEFT
   …SFTTrainer from peft import LoraConfig dataset = load_dataset("trl-lib/Capybara", split="train") trainer = SFTTrainer(…
showing 1–4 of 14 matching all terms (+1650 partial) · next: --page 2 · read: hf docs read <id>

models:
   model:mmint6424/qwen2_5vl_7b_lora_sft   image-text-to-text · 429 dl · 0 likes
   model:Moeblack/Qwen3.8-27B-chinese-taste-sft-lora   text-generation · 248 dl · 20 likes
   more: --scope models --hub-limit N

papers:
   paper:2605.09015   LLiMba: Sardinian on a Single GPU -- Adapting a 3B Language Model to a Vanishing Romance Language (2026, 1▲)
   paper:2609.36585   Transformers Stop Thinking Too Early, and a Tiny LoRA Fixes It (2026, 21▲)
   more: --scope papers --hub-limit N
```

```console
$ hf docs read trl/sft_trainer#train-adapters-with-peft --max-chars 700
<!-- trl 1.20.0 · sft_trainer#train-adapters-with-peft · https://huggingface.co/docs/trl/v1.20.0/sft_trainer#train-adapters-with-peft · chars 0–481 of 1353 -->
### Train adapters with PEFT
...
<!-- cut at char 481 of 1353 · continue: hf docs read trl/sft_trainer#train-adapters-with-peft --offset 481 --max-chars 700 -->
```

```console
$ hf docs search "qwenn3 lorra" --scope docs
no docs section matches any of: qwenn3 lorra
  did you mean: qwenn3 → qwen3, qwen36, qwen35
  did you mean: lorra → lora, lorax, lora2
```

More:

```bash
hf docs read trl/sft_trainer --toc                       # sections of a page, with sizes
hf docs search "gradient checkpointing" --lib trl==1.19.0  # pin a version; ids come back as trl@1.19.0/...
hf docs search "chat template" --lib transformers,trl    # restrict libraries
hf docs search "image segmentation" --scope models,datasets,spaces
hf docs read model:Qwen/Qwen3-8B                         # model card; also dataset:, space:, paper:
hf docs libs                                             # what was detected and what is indexed
hf docs index --all-libs                                 # pre-build every library's index
hf docs agent-instructions >> AGENTS.md                  # tell agents to use it
```

## How it works

- **Source.** Each library's docs publish `llms.txt` (page index) and `llms-full.txt` (every
  page concatenated) per version, e.g. `huggingface.co/docs/trl/v1.20.0/llms-full.txt`. One
  download per (library, version) gives every page. When a version has no `llms-full.txt`,
  pages are fetched one by one from their `.md` URLs.
- **Index.** Pages are split into sections at their headings (code fences respected,
  `[[anchor]]` ids kept). Each section gets an id `lib/page#anchor` and is indexed in a local
  SQLite FTS5 table, BM25-ranked, with headings weighted ×6. The index lives in
  `~/.cache/hf-docs/` (override with `$HF_DOCS_CACHE`).
- **Freshness.** Released versions never change, so they're indexed once and kept.
  Unversioned docs (the Hub docs, `main`) are refreshed after 24 hours. The newest released
  version is checked daily and shown as `trl 1.19.0 (latest 1.20.0)` when you're behind.
- **Versions.** An installed `X.Y.Z` maps to `vX.Y.Z` docs, then `vX.Y.0`, then the latest
  release, with a `note:` whenever it falls back. Pre-releases (`.dev0`, `rc`) map to `main`.
  When no environment is found, it uses the latest docs of a default set of libraries and
  says so.
- **Search.** Every word must match (as a prefix, so `lora` finds `LoraConfig`). Dotted or
  underscored names are exact phrases, so `qwen3.8` doesn't match every `qwen3` page.
  Results matching only some terms are listed after the full matches and say which terms
  they lack. A page can fill at most 2 slots before other pages get a turn.
- **Hub.** Models, datasets and Spaces come from `/api/{models,datasets,spaces}?search=`
  (sorted by downloads), papers from `/api/papers/search`. `HF_TOKEN` is used when set. A Hub
  failure is reported inline and never hides the docs results.
- **No dependencies.** Standard library only (urllib, sqlite3), Python ≥ 3.10.

## Known gaps / next experiments

- First use of a large library is slow: transformers' `llms-full.txt` is ~30 MB, about 50 s
  to download and index. A daily job that publishes prebuilt indexes to a bucket, pulled at
  most once a day, would make the first search instant.
- Ranking is plain BM25 on lexical matches. "How do I train only on completions" will not find
  `completion_only_loss` unless the words overlap. Hybrid or embedding retrieval is the
  obvious next step, and should be measured on a small judged query set before it ships.
- "Deprecated" is a keyword flag (`⚠ this section mentions a deprecation`), not real API
  diffing. Neither "exists only on main" nor "changed since your version" is implemented.
- Hub model/dataset/Space search is the Hub's substring search on repo ids, so multi-word
  natural-language queries often return nothing there; papers search does better.
- Environment detection reads `*.dist-info` directories only. Lockfiles (`uv.lock`,
  `poetry.lock`) and Windows are not tested.

Prior art: [Wauplin/hf-docs](https://github.com/Wauplin/hf-docs) (an agentic Q&A extension over
the docs; this one returns pointers and exact text instead of answers, and installing both
collides on the `hf docs` name), [davanstrien/hf-find](https://github.com/davanstrien/hf-find).

## Development

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/pytest -q          # offline tests
.venv/bin/ruff check src tests && .venv/bin/ruff format src tests
```

# hf-docsearch (experimental)

An `hf` CLI extension that lets coding agents **search and read huggingface.co/docs and the Hub**
from the shell, for the library versions installed in the project they are working on.

```bash
hf extensions install tarekziade/hf-docsearch
hf docsearch search "lora qwen sft"
hf docsearch read trl/sft_trainer#train-adapters-with-peft
hf docsearch grep 'assistant_only_loss\s*='
```

It returns pointers and exact text, not answers. To get an answer written by an LLM over
the docs, see [Wauplin/hf-docs](https://github.com/Wauplin/hf-docs) (`hf docs "<question>"`).
The two are complementary, and this extension borrows its daily prebuilt-archive idea.

## Why

Agents answer Hugging Face API questions from memory, and these APIs move fast. When an agent
does go to the docs, it has to know which library's `llms.txt` to open, guess page URLs, and
read pages through a fetch tool that may summarize them (the summary can invent API or
checkpoint names that are not on the page) or cut them off.

`hf docsearch` turns that into three commands, modelled on `hf papers search` / `hf papers read`:

- **One query covers every library and the Hub.** `search` covers the docs of every HF library
  installed in the project, plus the Hub docs and models (datasets, Spaces and papers with
  `--scope`). The agent doesn't need to know which library holds the answer.
- **Results are pointers, reads are exact.** `search` and `grep` return section ids. `read`
  returns the section's Markdown byte for byte, never a summary.
- **It uses the versions you have installed.** It finds the project's environment (`$VIRTUAL_ENV`,
  `./.venv`, … walking up from the current folder) and reads the installed versions from its
  `*.dist-info` directories. It never relies on `hf`'s own interpreter, which runs in an
  isolated environment. With `transformers==5.27.0` installed you get the v5.27.0 docs, and
  every result shows its version.
- **It never hides what's missing.** Every list says how many sections match
  (`14 sections have all terms; 1,650 more have some · showing 1–4`). Results that match
  only some terms are labelled `(partial: no 'qwen3.8')`, every cut says where it cut and how
  to continue, and a miss says so with suggestions instead of returning an empty list.
- **Output fits in one tool call.** It's compact by default, with `--max-chars` as a hard
  budget and `--json` for scripts.

## Examples

```console
$ hf docsearch search "lora qwen sft" -n 4 --hub-limit 2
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
14 sections have all terms; 1,650 more have some (marked partial) · showing 1–4 · next: --page 2 · read: hf docsearch read <id>

models:
   model:mmint6424/qwen2_5vl_7b_lora_sft   image-text-to-text · 429 dl · 0 likes
   model:Moeblack/Qwen3.8-27B-chinese-taste-sft-lora   text-generation · 248 dl · 20 likes
   more: --scope models --hub-limit N
```

Model results list the original checkpoints first, then fine-tunes, then quantized copies,
which are marked as not trainable:

```console
$ hf docsearch search "Qwen3.8" --scope models --hub-limit 3
models:
   model:Qwen/Qwen3.8-27B   image-text-to-text · 3.5M dl · 21.6k likes · base model of 42 matching repos
   model:Qwen/Qwen3.8-Flash-Next   image-text-to-text · 295.1k dl · 7.5k likes · base model of 16 matching repos
   model:JSon-AI/Qwen3.8-Flash-Next-Basalt-Uncensored   text-generation · 133.4k dl · 7 likes
   more: --scope models --hub-limit N
```

```console
$ hf docsearch grep 'assistant_only_loss\s*=' -n 3
trl 1.20.0 · peft 0.22.0 · transformers 5.27.0 · hub   (detected from ./.venv)

  1 transformers/model_doc/beam#notes  L131: - **Training.** The chat template marks the assistant output for …
  2 trl/chat_templates#chat-templates  L16: - **SFT with `assistant_only_loss=True`** needs `{% generation %}` / `{% endgeneration %}` markers …
  3 trl/chat_templates#training-templates  L37: Patched templates that fix training-specific issues. …
showing 1–3 of 7 lines in 5 sections (3 pages) · next: --page 2 · read: hf docsearch read <id>
```

```console
$ hf docsearch read trl/sft_trainer#train-adapters-with-peft --max-chars 700
<!-- trl 1.20.0 · sft_trainer#train-adapters-with-peft · https://huggingface.co/docs/trl/v1.20.0/sft_trainer#train-adapters-with-peft · chars 0–481 of 1353 -->
### Train adapters with PEFT
...
<!-- cut at char 481 of 1353 · continue: hf docsearch read trl/sft_trainer#train-adapters-with-peft --offset 481 --max-chars 700 -->
```

```console
$ hf docsearch search "qwenn3 lorra" --scope docs
no docs section matches any of: qwenn3 lorra
  did you mean: qwenn3 → qwen3, qwen36, qwen35
  did you mean: lorra → lora, lorax, lora2
```

More:

```bash
hf docsearch read trl/sft_trainer --toc                       # sections of a page, with sizes
hf docsearch search "gradient checkpointing" --lib trl==1.19.0  # pin a version; ids come back as trl@1.19.0/...
hf docsearch search "chat template" --lib transformers,trl    # restrict libraries
hf docsearch search "image segmentation" --scope models,datasets,spaces
hf docsearch read model:Qwen/Qwen3-8B                         # model card; also dataset:, space:, paper:
hf docsearch libs                                             # what was detected, what is indexed, cache path
hf docsearch index --all-libs                                 # pre-build every library's index
hf docsearch agent-instructions >> AGENTS.md                  # tell agents to use it
```

## How it works

- **Source.** Each library's docs publish `llms.txt` (page index) and `llms-full.txt` (every
  page concatenated) per version, e.g. `huggingface.co/docs/trl/v1.20.0/llms-full.txt`.
- **Prebuilt index.** Downloading `llms-full.txt` is the slow part: transformers' file is
  30 MB, served uncompressed at about 1 MB/s, so roughly 30 s. Indexing it takes under a
  second. So, as in Wauplin/hf-docs, a daily job (`.github/workflows/publish-index.yml`)
  publishes the docs to a public Hub bucket, `tarekziade/hf-docsearch-index`, but per
  (library, version), so a project pulls only what it uses:
  `shards/transformers/v5.27.0.jsonl.gz` is 9.4 MB, about half of it section vectors.
  - A `manifest.json` lists each shard's size and sha256. It's re-checked at most once a day
    with a conditional request.
  - A shard whose sha256 hasn't changed is never downloaded again.
  - A shard that doesn't match the manifest is discarded with a message, and the library is
    fetched from the docs server instead.
  - Shards are data, not archives: no extraction, and no paths are taken from the download.
  - Set `HF_DOCSEARCH_BUCKET=` (empty) to always go to the docs server, or
    `HF_DOCSEARCH_BUCKET=file:///dir` to use a local mirror.
- **Fallbacks.** If no shard is listed, it uses `llms-full.txt` from the docs server. For
  unversioned docs, a conditional request (`If-None-Match`) skips unchanged content. Versions
  published without `llms-full.txt` are fetched one `.md` page at a time.
- **Index.** Pages are split into sections at their headings (code fences respected,
  `[[anchor]]` ids kept). Each section gets an id `lib/page#anchor` and is indexed in a local
  SQLite FTS5 table, BM25-ranked, with headings weighted ×6. The cache lives where
  `huggingface_hub.cached_assets_path("hf-docsearch")` would put it,
  `~/.cache/huggingface/assets/hf-docsearch/default/` (override with `$HF_DOCSEARCH_CACHE`).
- **Freshness.** Released versions never change, so they're indexed once and kept.
  Unversioned docs (the Hub docs, `main`) are re-checked after 24 hours. The newest released
  version is checked daily and shown as `trl 1.19.0 (latest 1.20.0)` when you're behind.
- **Versions.** An installed `X.Y.Z` maps to `vX.Y.Z` docs, then `vX.Y.0`, then the latest
  release, with a `note:` whenever it falls back. Pre-releases (`.dev0`, `rc`) map to `main`.
  When no environment is found, it uses the latest docs of a default set of libraries and
  says so.
- **Search.** Every word must match (as a prefix, so `lora` finds `LoraConfig`). Dotted or
  underscored names are exact phrases, so `qwen3.8` doesn't match every `qwen3` page.
  Results matching only some terms are listed after the full matches and say which terms
  they lack. A page can fill at most 2 slots before other pages get a turn.
- **Search by meaning.** Each section also has a vector from
  [minishlab/potion-base-8M](https://huggingface.co/minishlab/potion-base-8M), a static
  (model2vec) embedding: the mean of one 256-d vector per WordPiece token, so no torch. The
  query is embedded in pure Python from a 30 MB lookup table, downloaded once and pinned by
  revision and sha256. The 50 closest sections are merged with the 50 best word matches by
  reciprocal rank fusion. Sections that match no query term but are close in meaning are
  counted (`8 more only close in meaning`) and marked; `--words-only` turns this off.
  - Section vectors ship in the shards (int8, 258 bytes a section). A library built locally
    from the docs server gets them only if numpy is installed (`pip install
    'hf-docsearch[vectors]'`); otherwise the output says which libraries were searched by
    words only.
  - On 60 questions written blind from sampled guide sections of trl, peft and transformers,
    the right section was in the top 10 for 46 with meaning against 43 with words alone
    (MRR@10 0.60 against 0.50; right page 55 against 51), for about 0.1 s more a query.
    Qwen3-Embedding-0.6B found 52 alone, but needs torch and a 1.2 GB model.
- **Grep.** Python regex, line by line, over the same pages. Every hit is a section id plus a
  line number, with counts of lines, sections and pages.
- **Hub.** Models, datasets and Spaces come from `/api/{models,datasets,spaces}?search=`
  (sorted by downloads). For models it fetches the top 100 with their tags and re-ranks them:
  sorting by downloads alone puts `unsloth/Qwen3.8-27B-GGUF` above `Qwen/Qwen3.8-27B`. A repo
  that other results name in their `base_model:` tags, and that has no base model itself, is
  an original and goes first; then fine-tunes; then quantized copies (GGUF, MLX, GPTQ, AWQ,
  FP8, …), marked "for inference, not training". Papers from `/api/papers/search`. The token is `$HF_TOKEN` or the
  one `hf auth login` stored. A Hub failure is reported inline and never hides the docs
  results.
- **No dependencies.** Standard library only (urllib, sqlite3, gzip), Python ≥ 3.10, any OS.
  numpy is optional: it computes vectors for docs built locally, and speeds up scoring.

## Known gaps / next experiments

- Search by meaning was measured on 60 questions written from the sections they target,
  which favours word matching. The next check is a blind comparison on real agent questions,
  and whether a stronger embedder (Qwen3-Embedding, as hf-find uses) is worth torch.
- Deprecations are found by keyword: a result quotes the line that mentions one
  (`⚠ deprecation: The "keep_end" value is deprecated…`). It is not real API diffing. Neither "exists only on main" nor "changed since your version" is implemented.
- The bucket only holds versions that were *latest* on some day after the job started (plus
  `transformers@main`). Older versions come from the docs server the first time.
- Hub model/dataset/Space search is the Hub's substring search on repo ids, so multi-word
  natural-language queries often return nothing there; papers search does better.
- Environment detection reads `*.dist-info` directories only. Lockfiles (`uv.lock`,
  `poetry.lock`) and Windows are not tested.

## Compared with davanstrien/hf-find

[davanstrien/hf-find](https://github.com/davanstrien/hf-find) (`hf find`) is semantic search
over Hub **repos**: embeddings of a one-sentence summary of every model and dataset card
(Qwen3-Embedding-0.6B, 256-d), served by a Space, with filters for task, license, language,
parameter count, downloads and dates, plus `similar` and `trending`. `hf docsearch` searches
library **docs** for the versions you have installed, and reads them back exactly. They overlap
only on model search, where each is strong where the other is weak.

Four model queries, top 6 of each (2026-12-18; hf-find through its backend API with default
options, so without the CLI's near-duplicate collapse):

| Query | hf-find | hf-docsearch |
|---|---|---|
| `Qwen3.8` | no `Qwen/` repo: GGUF copies, `Qwen/Qwen3-8B` and `cuong1692001/Qwen3-8B_low` (it reads "Qwen3.8" as Qwen3-8B) | `Qwen/Qwen3.8-27B`, `Qwen/Qwen3.8-Flash-Next`, `Qwen/Qwen3.8-2.4T-A95B` first |
| `Qwen3.8`, sorted by downloads | four GGUF copies, then `Qwen/Qwen3-8B` | (same) |
| `Qwen3.8 27B base model for fine-tuning` | `magicworld7/qwen-404` (0 downloads), community copies; sorted by downloads, an AWQ INT4 copy first | nothing |
| `code generation model for Rust` | relevant Rust coders (`Gemma-4-RUST-CODER-12B`, `Aroow-Rust-Coder-9B`, …) | nothing |
| `small model for fill-in-the-middle code completion` | relevant FIM models (`Qwen2.5-Coder-1.5B-CodeFIM`, `fimmy-small-*`, JetBrains OpenCoder) | nothing |

- **Names:** all three official Qwen3.8 repos are in hf-find's index (`/lookup` finds them) but
  none reaches its top 6, with or without `hybrid=true` or `--sort-by downloads`: copies
  out-download the original. `hf docsearch` re-ranks by the Hub's `base_model:` tags, which
  every one of those GGUF copies carries, pointing at `Qwen/Qwen3.8-27B`.
- **Descriptions:** `hf docsearch` model search is the Hub's substring match on repo ids, so a
  sentence finds nothing. That is what hf-find is for.
- **Other differences:** hf-find returns summaries and points to `hf models card` /
  `hf datasets card`; `hf docsearch read model:<id>` returns the README. hf-find ships a
  `SKILL.md`, detects agents (TSV on stdout, hints on stderr) and has an evaluation set with an
  honest note on what recall against hand-picked ids can and cannot tell you. It depends on
  httpx, typer and a private `huggingface_hub` module; `hf docsearch` has no dependencies.

Use both: `hf docsearch` for docs and for a model you can name, `hf find` to discover models
and datasets from a description.

## Development

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/pytest -q          # offline tests
.venv/bin/ruff check src tests && .venv/bin/ruff format src tests

# build shards locally and use them
HF_DOCSEARCH_BUCKET= .venv/bin/hf-docsearch export /tmp/bucket --lib trl,peft
HF_DOCSEARCH_BUCKET=file:///tmp/bucket .venv/bin/hf-docsearch search "lora"
```

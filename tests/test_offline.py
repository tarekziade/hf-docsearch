"""Offline tests: parsing, sectioning, environment detection, version resolution and search honesty."""

from pathlib import Path

import pytest

from hf_docs import env, index, parse, search
from hf_docs.index import Resolved

FIXTURES = Path(__file__).parent / "fixtures"

LLMS_TXT = """# TRL

> blurb

Each page below links to its Markdown. The text of every page is in [llms-full.txt](https://huggingface.co/docs/trl/v1.20.0/llms-full.txt) (1.3 MB), and the text of each section in:

- [Getting started](https://huggingface.co/docs/trl/v1.20.0/llms-full/getting-started.txt): 4 pages, 16 KB

## Getting started

- [TRL](https://huggingface.co/docs/trl/v1.20.0/index.md): TRL is a full stack library
- [Installation](https://huggingface.co/docs/trl/v1.20.0/installation.md): You can install TRL
- [Quickstart](https://huggingface.co/docs/trl/v1.20.0/quickstart.md)
"""


def test_parse_llms_txt():
    pages, version, full = parse.parse_llms_txt(LLMS_TXT)
    assert version == "v1.20.0"
    assert full == "https://huggingface.co/docs/trl/v1.20.0/llms-full.txt"
    assert [p.path for p in pages] == ["index", "installation", "quickstart"]
    assert pages[1].summary == "You can install TRL"
    assert pages[0].group == "Getting started"


def test_split_llms_full_fixture():
    text = (FIXTURES / "trl-getting-started.txt").read_text()
    pages, _, _ = parse.parse_llms_txt(text)
    split = parse.split_llms_full(text, {p.url for p in pages})
    assert len(split) == len(pages) == 4
    install = split["https://huggingface.co/docs/trl/v1.20.0/installation.md"]
    assert install.startswith("# Installation")
    assert "# Quickstart" not in install  # stops at the next page


PAGE = """# SFT Trainer

Intro text.

## Quick start

```python
# not a heading
x = 1
```

## Customization

### Train adapters with PEFT

Use peft_config=LoraConfig().

## SFTTrainer[[trl.SFTTrainer]]

API.

## Quick start

again
"""


def test_sections_fences_anchors_and_nesting():
    secs = {s.anchor: s for s in parse.sections(PAGE)}
    assert list(secs) == [
        "sft-trainer",
        "quick-start",
        "customization",
        "train-adapters-with-peft",
        "trl.SFTTrainer",
        "quick-start-1",
    ]
    custom = secs["customization"]
    text = PAGE[custom.start : custom.end]
    assert "Train adapters with PEFT" in text and "SFTTrainer[[" not in text  # read includes subsections
    assert PAGE[custom.start : custom.leaf_end].strip() == "## Customization"  # index the leaf only
    assert secs["train-adapters-with-peft"].path == "Customization > Train adapters with PEFT"


def test_slugify():
    assert parse.slugify("Train adapters with PEFT") == "train-adapters-with-peft"
    assert parse.slugify("`qwen3_8_training.jinja`") == "qwen3_8_trainingjinja"


def _fake_env(root: Path, pkgs: dict[str, str]) -> Path:
    venv = root / ".venv"
    sp = venv / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    for name, ver in pkgs.items():
        (sp / f"{name}-{ver}.dist-info").mkdir()
    return venv


def test_detect_env_walks_up_and_maps_packages(tmp_path, monkeypatch):
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    _fake_env(tmp_path, {"trl": "1.20.0", "huggingface_hub": "1.18.0", "numpy": "2.0.0"})
    sub = tmp_path / "src" / "pkg"
    sub.mkdir(parents=True)
    e = env.detect(start=sub)
    assert e.found
    assert e.packages == {"trl": "1.20.0", "huggingface_hub": "1.18.0"}


def test_detect_env_none(tmp_path, monkeypatch):
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    (tmp_path / ".git").mkdir()
    assert not env.detect(start=tmp_path).found


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DOCS_CACHE", str(tmp_path / "cache"))
    d = index.connect()
    r = Resolved("trl", "v1.20.0", "1.20.0", "v1.20.0")
    url = "https://huggingface.co/docs/trl/v1.20.0/sft_trainer.md"
    page = parse.PageRef("SFT Trainer", url, "sft_trainer", "", "Trainers")
    other = PAGE.replace("SFT Trainer", "Qwen3.8 templates").replace("peft_config", "qwen3.8 chat template")
    url2 = "https://huggingface.co/docs/trl/v1.20.0/chat_templates.md"
    page2 = parse.PageRef("Chat templates", url2, "chat_templates", "", "Guides")
    index.store(d, r, [page, page2], {url: PAGE, url2: other}, "test")
    return d


def test_search_full_match_and_counts(db):
    res = search.search(db, "peft lora", ["trl@v1.20.0"], limit=5)
    assert res.total_all >= 1
    top = res.hits[0]
    assert top.ref == "sft_trainer#train-adapters-with-peft"
    assert top.missing == []
    assert top.url.endswith("/sft_trainer#train-adapters-with-peft")


def test_dotted_name_is_a_phrase_not_two_words(db):
    assert search.terms("qwen3.8 peft_config") == ["qwen3 8", "peft config"]
    res = search.search(db, "qwen3.8", ["trl@v1.20.0"], limit=5)
    assert {h.path for h in res.hits} == {"chat_templates"}


def test_partial_matches_are_labelled(db):
    res = search.search(db, "qwen3.8 peft_config", ["trl@v1.20.0"], limit=10)
    assert res.total_all == 0 and res.total >= 2
    assert all(h.missing for h in res.hits)
    assert {m for h in res.hits for m in h.missing} == {"qwen3.8", "peft_config"}  # shown as typed


def test_miss_suggests(db):
    res = search.search(db, "lorraconfig", ["trl@v1.20.0"], limit=5)
    assert res.total == 0
    assert res.suggestions and "loraconfig" in res.suggestions[0]


def test_resolve_prerelease_goes_to_main(db, monkeypatch):
    monkeypatch.setattr(index, "latest_version", lambda db, lib: "v5.27.0")
    r = index.resolve(db, "transformers", "5.28.0.dev0")
    assert r.version == "main" and "pre-release" in r.note
    r = index.resolve(db, "trl", "1.20.0")  # already indexed: no network
    assert r.version == "v1.20.0" and not r.note and not r.pinned

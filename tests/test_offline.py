"""Offline tests: parsing, sectioning, environment detection, version resolution and search honesty."""

from pathlib import Path

import pytest

from hf_docsearch import env, index, parse, search
from hf_docsearch.index import Resolved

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
    monkeypatch.setenv("HF_DOCSEARCH_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(index.embed, "has_numpy", lambda: False)  # never download the real model in tests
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


# ---------------------------------------------------------------- prebuilt shards (idea from Wauplin/hf-docs)


def _bucket(db, tmp_path, monkeypatch):
    from hf_docsearch import shards

    out = tmp_path / "bucket"
    entry = shards.export(db, "trl@v1.20.0", out)
    shards.write_manifest(out, {"trl@v1.20.0": entry}, {})
    monkeypatch.setenv("HF_DOCSEARCH_BUCKET", f"file://{out}")
    monkeypatch.setattr(index, "build", lambda *a, **k: pytest.fail("must not hit the docs server"))
    return out, entry


def test_shard_roundtrip_is_deterministic(db, tmp_path):
    from hf_docsearch import shards

    a = shards.export(db, "trl@v1.20.0", tmp_path / "a")
    b = shards.export(db, "trl@v1.20.0", tmp_path / "b")
    assert a["sha256"] == b["sha256"] and a["pages"] == 2
    pages, texts, source, _ = shards.decode((tmp_path / "a" / a["file"]).read_bytes())
    assert [p.path for p in pages] == ["sft_trainer", "chat_templates"]
    assert texts[pages[0].url] == PAGE and source == "test"


def test_ensure_pulls_shard_then_skips_unchanged(db, tmp_path, monkeypatch):
    _, entry = _bucket(db, tmp_path, monkeypatch)
    r = Resolved("trl", "v1.20.0", None, "v1.20.0")
    db.execute("DELETE FROM libs")  # force a pull
    index.ensure(db, r)
    row = db.execute("SELECT source, sha256 FROM libs WHERE key=?", (r.key,)).fetchone()
    assert row["source"] == "shard:test" and row["sha256"] == entry["sha256"]
    assert search.search(db, "peft lora", [r.key], 5).hits  # searchable

    from hf_docsearch import shards

    monkeypatch.setattr(shards, "fetch", lambda e: pytest.fail("unchanged shard re-downloaded"))
    index.ensure(db, r, refresh=True)  # same sha256: just touch


def test_corrupt_shard_falls_back_to_docs(db, tmp_path, monkeypatch):
    out, entry = _bucket(db, tmp_path, monkeypatch)
    (out / entry["file"]).write_bytes(b"tampered")
    built = []
    monkeypatch.setattr(index, "build", lambda db, r, etag=None: built.append(r.key))
    db.execute("DELETE FROM libs")
    index.ensure(db, Resolved("trl", "v1.20.0", None, "v1.20.0"))
    assert built == ["trl@v1.20.0"]


def test_unversioned_docs_not_modified_skips_download(db, monkeypatch):
    from hf_docsearch import net

    r = Resolved("hub", "latest", None, None)
    index.store(db, r, [], {}, "llms-full", etag='W/"abc"')
    monkeypatch.setenv("HF_DOCSEARCH_BUCKET", "")
    seen = {}

    def fake_get(url, **kw):
        if url.endswith("llms.txt"):
            return b"# Hub\n", {}
        seen["etag"] = kw.get("etag")
        raise net.NotModified(url)

    monkeypatch.setattr(net, "get", fake_get)
    monkeypatch.setattr(net, "get_text", lambda url, **kw: fake_get(url, **kw)[0].decode())
    index.build(db, r, etag='W/"abc"')
    assert seen["etag"] == 'W/"abc"'


def test_grep_reports_section_ids_and_counts(db):
    import re

    from hf_docsearch.grep import grep

    res = grep(db, re.compile(r"peft_config="), ["trl@v1.20.0"], limit=10)
    assert res.total == 1 and res.sections == 1
    h = res.hits[0]
    assert h.ref == "sft_trainer#train-adapters-with-peft" and "LoraConfig" in h.line
    res = grep(db, re.compile(r"^##"), ["trl@v1.20.0"], limit=2)
    assert res.total > 2 and len(res.hits) == 2  # counted past the page


def test_fix_doc_urls_rewrites_foreign_docs_id():
    pages = [
        parse.PageRef("I", "https://huggingface.co/docs/optimum.intel/main/installation.md", "installation", "", "")
    ]
    fixed, full = index.fix_doc_urls(
        "optimum-intel", pages, "https://huggingface.co/docs/optimum.intel/main/llms-full.txt"
    )
    assert fixed[0].url == "https://huggingface.co/docs/optimum-intel/main/installation.md"
    assert full == "https://huggingface.co/docs/optimum-intel/main/llms-full.txt"
    ok = [parse.PageRef("T", "https://huggingface.co/docs/trl/v1.20.0/index.md", "index", "", "")]
    assert index.fix_doc_urls("trl", ok, None)[0][0].url.endswith("/trl/v1.20.0/index.md")


def test_get_retries_429_then_drops_a_rejected_token(monkeypatch):
    import io
    import urllib.error

    from hf_docsearch import net

    calls = []

    class Resp(io.BytesIO):
        headers = {"Content-Type": "text/plain"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        calls.append(req.get_header("Authorization"))
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down", {"Retry-After": "0"}, None)
        if len(calls) == 2:
            raise urllib.error.HTTPError(req.full_url, 401, "bad token", {}, None)
        return Resp(b"ok")

    monkeypatch.setenv("HF_TOKEN", "hf_stale")
    monkeypatch.setattr(net.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(net.time, "sleep", lambda s: None)
    body, _ = net.get("/docs/trl/llms.txt")
    assert body == b"ok"
    assert calls == ["Bearer hf_stale", "Bearer hf_stale", None]


def test_rank_models_puts_originals_before_quantized_copies():
    from hf_docsearch.hub import rank_models

    items = [
        {"id": "unsloth/Q-27B-GGUF", "downloads": 9_000, "tags": ["gguf", "base_model:quantized:Q/Q-27B"]},
        {"id": "mlx-community/Q-27B-4bit", "downloads": 5_000, "tags": ["mlx", "base_model:quantized:Q/Q-27B"]},
        {"id": "someone/Q-27B-tuned", "downloads": 4_000, "tags": ["base_model:finetune:Q/Q-27B"]},
        {"id": "Q/Q-27B", "downloads": 1_000, "tags": ["transformers"]},
        {"id": "Q/Q-2T", "downloads": 10, "tags": ["transformers"]},
        {"id": "nobody/Q-merge", "downloads": 3_000, "tags": ["transformers"]},
    ]
    hits = rank_models(items, 6)
    assert [h.id for h in hits] == [
        "model:Q/Q-27B",
        "model:Q/Q-2T",  # same org as an original, though nothing builds on it
        "model:nobody/Q-merge",
        "model:someone/Q-27B-tuned",
        "model:unsloth/Q-27B-GGUF",
        "model:mlx-community/Q-27B-4bit",
    ]
    assert "base model of 3 matching repos" in hits[0].line
    assert "finetune of Q/Q-27B" in hits[3].line
    assert "not training" in hits[4].line
    assert len(rank_models(items, 2)) == 2


def test_deprecation_line_is_quoted_without_links():
    from hf_docsearch.search import deprecation_line

    md = "Intro.\n\nThe `keep_end` value is **deprecated**, see [the guide](/docs/x#y).\nMore."
    assert deprecation_line(md) == "The keep_end value is deprecated, see the guide."
    assert deprecation_line("nothing here") is None


# ---------------------------------------------------------------- search by meaning (embed.py)


def _tiny_model(tmp_path):
    """A stand-in for potion-base-8M: same file layout, five words, one axis each."""
    import json
    import struct
    from array import array

    from hf_docsearch import embed

    vocab = ["[PAD]", "[UNK]", "adapter", "##s", "lora", "chat", "template", "low", "rank"]
    axis = {"adapter": 0, "##s": 0, "lora": 0, "low": 0, "rank": 0, "chat": 1, "template": 1}
    table = array("f", [0.0] * (len(vocab) * embed.DIM))
    for i, w in enumerate(vocab):
        if w in axis:
            table[i * embed.DIM + axis[w]] = 1.0
    d = tmp_path / "model"
    d.mkdir()
    (d / "vocab.txt").write_text("\n".join(vocab) + "\n")
    header = json.dumps({"embeddings": {"dtype": "F32", "shape": [len(vocab), embed.DIM],
                                        "data_offsets": [0, len(table) * 4]}}).encode()  # fmt: skip
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + table.tobytes())
    return embed.Model(d)


def test_wordpiece_matches_bert_rules(tmp_path):
    m = _tiny_model(tmp_path)
    ids = m.tok.ids
    # lowercased, accents stripped, punctuation split off, ## continuations, unknown words dropped
    assert m.tok.encode("LoRA adapters, Chât-templàte zzz") == [
        ids["lora"], ids["adapter"], ids["##s"], ids["chat"], ids["template"]
    ]  # fmt: skip


def test_meaning_ranks_and_quantizes(tmp_path):
    from hf_docsearch import embed

    m = _tiny_model(tmp_path)
    q = m.embed("low rank")
    rows = [(1, embed.quantize(m.embed("chat template"))), (2, embed.quantize(m.embed("lora adapters")))]
    assert [sid for sid, _ in embed.top(q, rows, 2)] == [2, 1]
    assert len(rows[0][1]) == embed.RECORD and m.embed("zzz") is None


def test_search_adds_sections_close_in_meaning(db, tmp_path, monkeypatch):
    from hf_docsearch import embed

    m = _tiny_model(tmp_path)
    monkeypatch.setattr(embed, "model", lambda: m)
    rows = db.execute("SELECT s.id, s.hpath, p.md, s.start, s.leaf_end FROM sections s JOIN pages p ON p.id=s.page_id")
    with db:
        for r in rows.fetchall():
            v = m.embed(embed.section_text(r["hpath"], r["md"][r["start"] : r["leaf_end"]]))
            if v:
                db.execute("INSERT INTO vecs VALUES (?,?,?)", (r["id"], "trl@v1.20.0", embed.quantize(v)))
    # "low rank" is in no section's words, but it sits on the LoRA/adapter axis
    res = search.search(db, "low rank", ["trl@v1.20.0"], limit=5)
    assert res.total == 0 and res.by_meaning >= 1 and res.words_only == []
    assert res.hits and all(h.by_meaning and h.missing for h in res.hits)
    assert search.search(db, "low rank", ["trl@v1.20.0"], limit=5, meaning=False).hits == []
    # a library indexed without vectors is reported, not silently searched by words alone
    assert search.search(db, "peft", ["trl@v1.20.0", "peft@v0.22.0"], limit=5).words_only == ["peft@v0.22.0"]


def test_shard_carries_vectors_for_the_same_model_only(db, tmp_path, monkeypatch):
    from hf_docsearch import embed, shards

    sids = [r[0] for r in db.execute("SELECT id FROM sections ORDER BY id")]
    rec = embed.quantize([1.0] + [0.0] * (embed.DIM - 1))
    with db:
        db.executemany("INSERT INTO vecs VALUES (?,?,?)", [(s, "trl@v1.20.0", rec) for s in sids])
    e = shards.export(db, "trl@v1.20.0", tmp_path / "a")
    assert e["embed"] == embed.TAG
    body = (tmp_path / "a" / e["file"]).read_bytes()
    pages, _, _, vecs = shards.decode(body)
    assert sum(len(v) for v in vecs.values()) == len(sids) and all(x == rec for v in vecs.values() for x in v)
    monkeypatch.setattr(embed, "TAG", "another/model@0")
    assert shards.decode(body)[3] == {}  # vectors from another model are ignored, not mixed in

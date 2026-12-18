"""Prebuilt index shards, published to a public Hub bucket by a daily job.

The idea comes from Wauplin/hf-docs: one daily export into a bucket, pulled at most once a day,
skipped when its content hash has not changed. Here the unit is one (library, docs version)
pair, so a client pulls only the libraries its project uses:

    manifest.json                          {"format": 1, "shards": {"trl@v1.20.0": {...}}}
    shards/<lib>/<version>.jsonl.gz        header line, then one JSON page per line

A page may carry "vecs": base64 of one embed.RECORD per section, in section order, when the
header's "embed" names the model the client uses (embed.TAG). Older clients ignore both.

A shard holds the pages' exact Markdown, not a SQLite file: sectioning and FTS indexing take
under a second even for transformers, while downloading its 30 MB llms-full.txt from the docs
server takes ~30 s. The gzipped shard is ~5 MB. Shards are written deterministically (gzip
mtime 0), so an unchanged library keeps its sha256 and clients skip the download.

Shards are data, never code: no archive extraction, no paths taken from the download. Size and
sha256 are checked against the manifest before anything is parsed.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import sqlite3
import time
from pathlib import Path

from . import embed, net
from .parse import PageRef

FORMAT = 1
DEFAULT_BUCKET = "tarekziade/hf-docsearch-index"
DAY = 24 * 3600


def base() -> str | None:
    """Where shards come from: $HF_DOCSEARCH_BUCKET (a bucket id, or file:///dir), '' to disable."""
    v = os.environ.get("HF_DOCSEARCH_BUCKET", DEFAULT_BUCKET).strip()
    if not v:
        return None
    if v.startswith("file://"):
        return v.rstrip("/")
    return f"{net.BASE}/buckets/{v}/resolve"


def shard_file(lib: str, version: str) -> str:
    return f"shards/{lib}/{version}.jsonl.gz"


# ---------------------------------------------------------------- client


def _meta_get(db: sqlite3.Connection, k: str) -> str | None:
    row = db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return row[0] if row else None


def _meta_set(db: sqlite3.Connection, **kv: str) -> None:
    with db:
        for k, v in kv.items():
            db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (k, v))


def manifest(db: sqlite3.Connection) -> dict:
    """The bucket's manifest, re-checked at most once a day (conditional GET), cached in the index."""
    b = base()
    if b is None:
        return {}
    cached = _meta_get(db, f"manifest:{b}")
    checked = float(_meta_get(db, f"manifest_checked:{b}") or 0)
    if cached is not None and time.time() - checked < DAY:
        return json.loads(cached)
    try:
        body, hdrs = net.get(f"{b}/manifest.json", timeout=30, etag=_meta_get(db, f"manifest_etag:{b}"))
        data = json.loads(body)
        if data.get("format") != FORMAT:
            data = {}
        _meta_set(db, **{f"manifest:{b}": json.dumps(data), f"manifest_etag:{b}": hdrs.get("etag", "")})
    except net.NotModified:
        data = json.loads(cached or "{}")
    except net.NotFound:
        data = {}
        _meta_set(db, **{f"manifest:{b}": "{}"})
    except Exception:  # noqa: BLE001 - the bucket is an accelerator, never a requirement
        return json.loads(cached or "{}")
    _meta_set(db, **{f"manifest_checked:{b}": str(time.time())})
    return data


def lookup(db: sqlite3.Connection, key: str) -> dict | None:
    entry = manifest(db).get("shards", {}).get(key)
    return entry if isinstance(entry, dict) and {"file", "sha256", "size"} <= entry.keys() else None


class BadShard(Exception):
    pass


Decoded = tuple[list[PageRef], dict[str, str], str, dict[str, list[bytes]]]


def fetch(entry: dict) -> Decoded:
    """Download, verify and parse one shard: (pages, url -> markdown, original source, url -> vectors)."""
    b = base()
    if b is None:
        raise BadShard("no bucket configured")
    body, _ = net.get(f"{b}/{entry['file']}", timeout=600)
    if len(body) != entry["size"] or hashlib.sha256(body).hexdigest() != entry["sha256"]:
        raise BadShard(f"{entry['file']}: size or sha256 does not match the manifest")
    return decode(body)


def decode(body: bytes) -> Decoded:
    lines = gzip.decompress(body).decode("utf-8").splitlines()
    if not lines:
        raise BadShard("empty shard")
    header = json.loads(lines[0])
    if header.get("format") != FORMAT:
        raise BadShard(f"unsupported shard format {header.get('format')!r}")
    pages, texts, vecs = [], {}, {}
    use_vecs = header.get("embed") == embed.TAG
    for ln in lines[1:]:
        d = json.loads(ln)
        fields = ("path", "title", "url", "summary", "group", "md")
        if not all(isinstance(d.get(f), str) for f in fields):
            raise BadShard("malformed page record")
        pages.append(PageRef(d["title"], d["url"], d["path"], d["summary"], d["group"]))
        texts[d["url"]] = d["md"]
        if use_vecs and isinstance(d.get("vecs"), str):
            raw = base64.b64decode(d["vecs"], validate=True)
            if len(raw) % embed.RECORD:
                raise BadShard("malformed vectors")
            vecs[d["url"]] = [raw[i : i + embed.RECORD] for i in range(0, len(raw), embed.RECORD)]
    return pages, texts, str(header.get("source", "shard")), vecs


# ---------------------------------------------------------------- publisher


def encode(db: sqlite3.Connection, key: str) -> tuple[bytes, int]:
    lib_row = db.execute("SELECT * FROM libs WHERE key=?", (key,)).fetchone()
    with_vecs = db.execute("SELECT 1 FROM vecs WHERE key=? LIMIT 1", (key,)).fetchone() is not None
    header = {"format": FORMAT, "key": key, "source": lib_row["source"]}
    if with_vecs:
        header["embed"] = embed.TAG
    lines = [json.dumps(header, sort_keys=True)]
    n = 0
    for p in db.execute("SELECT * FROM pages WHERE key=? ORDER BY id", (key,)):
        n += 1
        rec = {"path": p["path"], "title": p["title"], "url": p["url"], "summary": p["summary"],
               "group": p["grp"], "md": p["md"]}  # fmt: skip
        if with_vecs:
            rows = db.execute(
                "SELECT v.v FROM sections s LEFT JOIN vecs v ON v.section_id = s.id WHERE s.page_id=? ORDER BY s.id",
                (p["id"],),
            )
            rec["vecs"] = base64.b64encode(b"".join(r[0] or bytes(embed.RECORD) for r in rows)).decode("ascii")
        lines.append(json.dumps(rec, ensure_ascii=False, sort_keys=True))
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9, mtime=0) as gz:  # mtime 0: same input, same bytes
        gz.write(("\n".join(lines) + "\n").encode("utf-8"))
    return buf.getvalue(), n


def export(db: sqlite3.Connection, key: str, out: Path) -> dict:
    lib, _, version = key.partition("@")
    body, n = encode(db, key)
    rel = shard_file(lib, version)
    path = out / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    e = {"file": rel, "sha256": hashlib.sha256(body).hexdigest(), "size": len(body), "pages": n,
         "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}  # fmt: skip
    if db.execute("SELECT 1 FROM vecs WHERE key=? LIMIT 1", (key,)).fetchone():
        e["embed"] = embed.TAG
    return e


def write_manifest(out: Path, entries: dict[str, dict], previous: dict) -> dict:
    """Merge into the previous manifest: released versions stay listed after they stop being latest."""
    shards = dict(previous.get("shards", {})) if previous.get("format") == FORMAT else {}
    for key, e in entries.items():
        old = shards.get(key)
        if old and old.get("sha256") == e["sha256"]:
            e = {**e, "built_at": old.get("built_at", e["built_at"])}
        shards[key] = e
    data = {"format": FORMAT, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "shards": dict(sorted(shards.items()))}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(data, indent=1) + "\n")
    return data

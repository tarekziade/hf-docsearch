"""Local, version-pinned index of huggingface.co/docs, in one SQLite file with FTS5.

One (library, docs version) pair is fetched once from the docs' own llms.txt / llms-full.txt
and kept: released versions never change, so they are never re-fetched. Unversioned docs
(the Hub docs, `main`) are refreshed when older than a day.
"""

from __future__ import annotations

import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import net
from .parse import clean_page, parse_llms_txt, sections, split_llms_full

DAY = 24 * 3600
SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS libs (
    key TEXT PRIMARY KEY,          -- trl@v1.20.0, hub@latest
    lib TEXT, version TEXT, fetched_at REAL, pages INTEGER, source TEXT
);
CREATE TABLE IF NOT EXISTS latest (lib TEXT PRIMARY KEY, version TEXT, checked_at REAL);
CREATE TABLE IF NOT EXISTS pages (
    id INTEGER PRIMARY KEY, key TEXT, path TEXT, title TEXT, url TEXT, summary TEXT, grp TEXT, md TEXT
);
CREATE INDEX IF NOT EXISTS pages_key_path ON pages(key, path);
CREATE TABLE IF NOT EXISTS sections (
    id INTEGER PRIMARY KEY, page_id INTEGER, anchor TEXT, title TEXT, level INTEGER, hpath TEXT,
    start INTEGER, leaf_end INTEGER, end_ INTEGER
);
CREATE INDEX IF NOT EXISTS sections_page ON sections(page_id);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
    key UNINDEXED, heading, body, tokenize = 'porter unicode61'
);
"""


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(net.cache_dir() / "index.sqlite3", timeout=60)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    row = db.execute("SELECT v FROM meta WHERE k='schema'").fetchone()
    if row is None:
        db.execute("INSERT INTO meta VALUES ('schema', ?)", (str(SCHEMA_VERSION),))
        db.commit()
    return db


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- version resolution


@dataclass
class Resolved:
    lib: str
    version: str  # docs version segment: "v1.20.0", "main" or "latest" (unversioned docs)
    installed: str | None  # what the environment has, if anything
    latest: str | None  # newest released docs version, if the library is versioned
    note: str = ""
    pinned: bool = False  # chosen with --lib X==V or an id like X@V/..., not from the environment

    @property
    def key(self) -> str:
        return f"{self.lib}@{self.version}"

    @property
    def label(self) -> str:
        v = self.version
        shown = v.removeprefix("v")
        s = f"{self.lib} {shown}" if v != "latest" else self.lib
        if self.latest and v.startswith("v") and self.latest != v:
            s += f" (latest {self.latest[1:]})"
        return s


def latest_version(db: sqlite3.Connection, lib: str) -> str | None:
    """Newest docs version, read off the unversioned llms.txt links. None = unversioned docs."""
    row = db.execute("SELECT version, checked_at FROM latest WHERE lib=?", (lib,)).fetchone()
    if row and time.time() - row["checked_at"] < DAY:
        return row["version"] or None
    text = net.get_text(f"/docs/{lib}/llms.txt")
    _, version, _ = parse_llms_txt(text)
    db.execute("INSERT OR REPLACE INTO latest VALUES (?, ?, ?)", (lib, version or "", time.time()))
    db.commit()
    return version


def _exists(url: str) -> bool:
    try:
        net.get(url, timeout=30)
        return True
    except net.NotFound:
        return False


def resolve(db: sqlite3.Connection, lib: str, installed: str | None, pinned: str | None = None) -> Resolved:
    r = _resolve(db, lib, installed, pinned)
    r.pinned = pinned is not None
    return r


def _resolve(db: sqlite3.Connection, lib: str, installed: str | None, pinned: str | None) -> Resolved:
    latest = latest_version(db, lib)
    if latest is None:
        return Resolved(lib, "latest", installed, None)
    want = pinned or installed
    if want is None:
        return Resolved(lib, latest, None, latest)
    if want in ("main", "latest"):
        return Resolved(lib, latest if want == "latest" else "main", installed, latest)
    want = want.lstrip("v")
    if re.search(r"(dev|rc|a|b)\d*$|\+", want):
        return Resolved(lib, "main", installed, latest, f"{lib} {want} is a pre-release: using main docs")
    m = re.match(r"(\d+)\.(\d+)", want)
    candidates = [f"v{want}"] + ([f"v{m[1]}.{m[2]}.0"] if m else [])
    for cand in dict.fromkeys(candidates):
        if db.execute("SELECT 1 FROM libs WHERE key=?", (f"{lib}@{cand}",)).fetchone() or _exists(
            f"/docs/{lib}/{cand}/llms.txt"
        ):
            note = "" if cand == f"v{want}" else f"no docs for {lib} {want}: using {cand[1:]}"
            return Resolved(lib, cand, installed, latest, note)
    return Resolved(lib, latest, installed, latest, f"no docs for {lib} {want}: using latest {latest[1:]}")


# ---------------------------------------------------------------- building


def is_fresh(db: sqlite3.Connection, r: Resolved) -> bool:
    row = db.execute("SELECT fetched_at FROM libs WHERE key=?", (r.key,)).fetchone()
    if row is None:
        return False
    if r.version.startswith("v"):
        return True  # released docs are immutable
    return time.time() - row["fetched_at"] < DAY


def ensure(db: sqlite3.Connection, r: Resolved, refresh: bool = False) -> None:
    if not refresh and is_fresh(db, r):
        return
    build(db, r)


def build(db: sqlite3.Connection, r: Resolved) -> None:
    base = f"/docs/{r.lib}" + ("" if r.version == "latest" else f"/{r.version}")
    t0 = time.time()
    log(f"hf-docs: indexing {r.label} (one-time for this version) …")
    pages, _, full_url = parse_llms_txt(net.get_text(f"{base}/llms.txt"))
    urls = {p.url for p in pages}
    texts: dict[str, str] = {}
    source = "pages"
    try:
        full = net.get_text(full_url or f"{base}/llms-full.txt", timeout=600)
        texts = split_llms_full(full, urls)
        source = "llms-full"
    except net.NotFound:
        pass
    missing = [p for p in pages if p.url not in texts]
    if missing:
        log(f"hf-docs:   fetching {len(missing)} pages one by one")

        def fetch(u: str) -> tuple[str, str | None]:
            try:
                return u, clean_page(net.get_text(u))
            except net.NotFound:
                return u, None

        with ThreadPoolExecutor(16) as ex:
            for u, t in ex.map(fetch, [p.url for p in missing]):
                if t is not None:
                    texts[u] = t

    n = store(db, r, pages, texts, source)
    log(f"hf-docs:   {n}/{len(pages)} pages from {source} in {time.time() - t0:.1f}s")
    if n < len(pages):
        log(f"hf-docs:   {len(pages) - n} pages listed in llms.txt could not be fetched")


def store(db: sqlite3.Connection, r: Resolved, pages: list, texts: dict[str, str], source: str) -> int:
    with db:
        old = [row["id"] for row in db.execute("SELECT id FROM pages WHERE key=?", (r.key,))]
        if old:
            q = ",".join("?" * len(old))
            sids = [row["id"] for row in db.execute(f"SELECT id FROM sections WHERE page_id IN ({q})", old)]
            for i in range(0, len(sids), 900):
                chunk = sids[i : i + 900]
                db.execute(f"DELETE FROM fts WHERE rowid IN ({','.join('?' * len(chunk))})", chunk)
            db.execute(f"DELETE FROM sections WHERE page_id IN ({q})", old)
            db.execute("DELETE FROM pages WHERE key=?", (r.key,))
        n = 0
        for p in pages:
            md = texts.get(p.url)
            if md is None:
                continue
            n += 1
            cur = db.execute(
                "INSERT INTO pages (key, path, title, url, summary, grp, md) VALUES (?,?,?,?,?,?,?)",
                (r.key, p.path, p.title, p.url, p.summary, p.group, md),
            )
            pid = cur.lastrowid
            for s in sections(md):
                heading = " ".join(x for x in (p.title, s.path) if x)
                cur = db.execute(
                    "INSERT INTO sections (page_id, anchor, title, level, hpath, start, leaf_end, end_)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (pid, s.anchor, s.title or p.title, s.level, s.path, s.start, s.leaf_end, s.end),
                )
                db.execute(
                    "INSERT INTO fts (rowid, key, heading, body) VALUES (?,?,?,?)",
                    (cur.lastrowid, r.key, heading, md[s.start : s.leaf_end]),
                )
        db.execute(
            "INSERT OR REPLACE INTO libs VALUES (?,?,?,?,?,?)", (r.key, r.lib, r.version, time.time(), n, source)
        )
    return n


def available_libs() -> list[dict]:
    """Every library with docs under huggingface.co/docs (external sites like gradio.app excluded)."""
    data, _ = net.get_json("/api/docs")
    return [d for d in data if str(d.get("url", "")).startswith("/docs/")]

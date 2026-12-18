"""Ranked section search over the local index. Never silent about what it left out.

Words (FTS5 BM25) and meaning (embed.py vectors) are merged by reciprocal rank fusion: on 60 blind
questions that found the right section in the top 10 for 46 against 43 for words alone.
"""

from __future__ import annotations

import difflib
import re
import sqlite3
from dataclasses import dataclass, field

from . import embed

STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how", "i",
    "in", "is", "it", "my", "of", "on", "or", "the", "to", "use", "using", "what", "when", "with", "you",
}  # fmt: skip
PER_PAGE_CAP = 2  # sections from one page before the next page gets a turn
FUSE_DEPTH = 50  # how many of each ranking enter the fusion
RRF_K = 60


def terms(query: str) -> list[str]:
    """Words, plus dotted/underscored names kept whole as phrases: qwen3.8 -> "qwen3 8", peft_config -> "peft config".

    The FTS tokenizer splits on '.' and '_', so searching qwen3.8 as two words would match every
    qwen3 page and hide that no page mentions Qwen3.8 at all.
    """
    return list(display_terms(query))


def display_terms(query: str) -> dict[str, str]:
    """FTS phrase -> the form the user typed."""
    found = re.findall(r"[A-Za-z0-9]+(?:[._\-][A-Za-z0-9]+)*", query)
    pairs = [(" ".join(re.split(r"[._\-]", w.lower())), w) for w in found]
    keep = [(t, w) for t, w in pairs if " " in t or (t not in STOP and len(t) > 1)]
    return dict(keep or pairs)


def fts_term(t: str) -> str:
    """Words match as prefixes so `lora` finds `LoraConfig` and `sft` finds `SFTTrainer` (CamelCase is one token).

    A phrase ending in a number stays exact: `qwen3.8` must not match `qwen3-80B`.
    """
    last = t.rsplit(" ", 1)[-1]
    if len(last) >= 3 and not last.isdigit():
        return f'"{t}"*'
    return f'"{t}"'


def _fts(ts: list[str], op: str) -> str:
    return f" {op} ".join(fts_term(t) for t in ts)


@dataclass
class Hit:
    section_id: int
    key: str  # trl@v1.20.0
    path: str  # sft_trainer
    anchor: str
    title: str
    hpath: str
    url: str
    size: int  # chars `read` would return for this id
    snippet: str
    matched: list[str]
    missing: list[str]
    deprecated: str | None  # the line that mentions a deprecation, if any
    by_meaning: bool = False  # among the closest sections by meaning

    @property
    def ref(self) -> str:
        return self.path + (f"#{self.anchor}" if self.anchor else "")


@dataclass
class Result:
    terms: list[str]
    keys: list[str]
    total: int  # sections matching at least one term
    total_all: int  # sections matching every term
    hits: list[Hit] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    elsewhere: dict[str, int] = field(default_factory=dict)
    by_meaning: int = 0  # sections that match no query term, listed because they are close in meaning
    words_only: list[str] = field(default_factory=list)  # keys searched without vectors
    meaning_error: str | None = None


def _by_meaning(db: sqlite3.Connection, query: str, keys: list[str], res: Result) -> list[int]:
    """Section ids closest to the query in meaning, best first. Records what it could not search."""
    q = ",".join("?" * len(keys))
    rows = [(r[0], r[1]) for r in db.execute(f"SELECT section_id, v FROM vecs WHERE key IN ({q})", keys)]
    have = {r[0] for r in db.execute(f"SELECT DISTINCT key FROM vecs WHERE key IN ({q})", keys)}
    res.words_only = [k for k in keys if k not in have]
    if not rows:
        return []
    try:
        qv = embed.model().embed(query)
    except Exception as e:  # noqa: BLE001 - meaning search is an addition, never a requirement
        res.meaning_error = f"{type(e).__name__}: {e}"
        return []
    return [sid for sid, _ in embed.top(qv, rows, FUSE_DEPTH)] if qv else []


def _fuse(words: list[int], meaning: list[int]) -> list[int]:
    score: dict[int, float] = {}
    for lst in (words[:FUSE_DEPTH], meaning):  # words first: ties keep the word match ahead
        for i, sid in enumerate(lst):
            score[sid] = score.get(sid, 0.0) + 1 / (RRF_K + i)
    return sorted(score, key=lambda x: -score[x])


def _rows(db: sqlite3.Connection, match: str, keys: list[str]) -> list[sqlite3.Row]:
    q = ",".join("?" * len(keys))
    return db.execute(
        f"""SELECT fts.rowid AS sid, fts.key AS key, bm25(fts, 0.0, 6.0, 1.0) AS score,
                   snippet(fts, 2, '', '', '…', 18) AS snip
            FROM fts WHERE fts MATCH ? AND fts.key IN ({q}) ORDER BY score""",
        (match, *keys),
    ).fetchall()


def _has(db: sqlite3.Connection, sid: int, term: str) -> bool:
    return db.execute("SELECT 1 FROM fts WHERE rowid=? AND fts MATCH ?", (sid, fts_term(term))).fetchone() is not None


def deprecation_line(md: str) -> str | None:
    """The first line of a section that mentions a deprecation, trimmed, so an agent can judge it."""
    for line in md.splitlines():
        if re.search(r"\bdeprecat", line, re.I):
            line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)  # [text](url) -> text
            line = re.sub(r"\s+", " ", re.sub(r"[*`>#]|<[^>]+>", "", line)).strip()
            m = re.search(r"\bdeprecat", line, re.I)
            if len(line) > 200:  # keep the words around the mention
                a = max(0, m.start() - 90)
                line = ("…" if a else "") + line[a : a + 190].strip() + "…"
            return line
    return None


def clean_snippet(s: str) -> str:
    s = re.sub(r"```\w*|^#+\s*|\s#+\s", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def search(
    db: sqlite3.Connection, query: str, keys: list[str], limit: int, page: int = 1, meaning: bool = True
) -> Result:
    shown = display_terms(query)
    ts = list(shown)
    res = Result([shown[t] for t in ts], keys, 0, 0)
    if not ts or not keys:
        return res
    all_rows = _rows(db, _fts(ts, "AND"), keys)
    res.total_all = len(all_rows)
    ranked = list(all_rows)
    if len(ts) > 1:
        seen = {r["sid"] for r in all_rows}
        partial = [r for r in _rows(db, _fts(ts, "OR"), keys) if r["sid"] not in seen]
        # partial matches rank below full matches, then by how many terms they carry, then bm25
        scored = []
        for r in partial[:400]:
            n = sum(_has(db, r["sid"], t) for t in ts)
            scored.append((-n, r["score"], r))
        scored.sort(key=lambda x: (x[0], x[1]))
        ranked += [r for _, _, r in scored] + partial[400:]
    res.total = len(ranked)

    close = _by_meaning(db, query, keys, res) if meaning else []
    if close:
        by_sid = {r["sid"]: r for r in ranked}
        fused = _fuse([r["sid"] for r in ranked], close)
        extra = [sid for sid in close if sid not in by_sid]
        res.by_meaning = len(extra)
        for sid in extra:
            m = db.execute(
                "SELECT p.key, p.md, s.start, s.leaf_end FROM sections s JOIN pages p ON p.id = s.page_id WHERE s.id=?",
                (sid,),
            ).fetchone()
            body = re.sub(r"\s+", " ", m["md"][m["start"] : m["leaf_end"]]).strip()
            by_sid[sid] = {
                "sid": sid,
                "key": m["key"],
                "score": 0.0,
                "snip": body[:140] + ("…" if len(body) > 140 else ""),
            }
        listed = set(fused)
        ranked = [by_sid[sid] for sid in fused] + [r for r in ranked if r["sid"] not in listed]
    close_set = set(close)

    # diversity: at most PER_PAGE_CAP sections of one page before other pages get a turn
    meta = {}
    order, deferred, per_page = [], [], {}
    need = limit * page
    for r in ranked:
        if len(order) >= need:
            break
        m = db.execute(
            """SELECT s.page_id, s.anchor, s.title, s.hpath, s.start, s.end_, s.leaf_end, p.path, p.url, p.md
               FROM sections s JOIN pages p ON p.id = s.page_id WHERE s.id=?""",
            (r["sid"],),
        ).fetchone()
        meta[r["sid"]] = m
        c = per_page.get(m["page_id"], 0)
        if c >= PER_PAGE_CAP:
            deferred.append(r)
            continue
        per_page[m["page_id"]] = c + 1
        order.append(r)
    order += deferred
    for r in order[limit * (page - 1) : need]:
        m = meta[r["sid"]]
        leaf = m["md"][m["start"] : m["leaf_end"]]
        matched = [t for t in ts if _has(db, r["sid"], t)]
        res.hits.append(
            Hit(
                r["sid"], r["key"], m["path"], m["anchor"], m["title"], m["hpath"],
                m["url"].removesuffix(".md") + (f"#{m['anchor']}" if m["anchor"] else ""),
                m["end_"] - m["start"],
                clean_snippet(r["snip"]),
                [shown[t] for t in matched], [shown[t] for t in ts if t not in matched],
                deprecation_line(leaf),
                r["sid"] in close_set,
            )
        )  # fmt: skip

    if res.total == 0:  # no word matched anywhere: say so even when meaning found something
        res.suggestions = suggest(db, ts)
        res.elsewhere = elsewhere(db, ts, keys)
    return res


def suggest(db: sqlite3.Connection, ts: list[str]) -> list[str]:
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.vocab USING fts5vocab(main, fts, 'row')")
    out = []
    for t in ts:
        if " " in t:
            continue  # phrases: the per-word check below would be misleading
        if db.execute("SELECT 1 FROM temp.vocab WHERE term=?", (t,)).fetchone():
            continue
        cands = [
            r[0]
            for r in db.execute(
                "SELECT term FROM temp.vocab WHERE term >= ? AND term < ? ORDER BY doc DESC LIMIT 2000",
                (t[:2], t[:2] + "\uffff"),
            )
        ]
        close = difflib.get_close_matches(t, cands, n=3, cutoff=0.75)
        if close:
            out.append(f"{t} → {', '.join(close)}")
    return out


def elsewhere(db: sqlite3.Connection, ts: list[str], keys: list[str]) -> dict[str, int]:
    others = [r["key"] for r in db.execute("SELECT key FROM libs") if r["key"] not in keys]
    found = {}
    for k in others:
        n = db.execute("SELECT count(*) FROM fts WHERE fts MATCH ? AND key=?", (_fts(ts, "AND"), k)).fetchone()[0]
        if n:
            found[k] = n
    return found

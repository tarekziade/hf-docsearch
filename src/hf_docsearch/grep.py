"""Regex search over the exact Markdown, for what ranked search is bad at.

BM25 finds topics. An agent also needs exact patterns: `assistant_only_loss=True`, every
`def compute_loss(`, a deprecation message. Wauplin/hf-docs's agent leans on an `fs_grep` tool
for this; here it runs over the same versioned pages `search` uses, and every hit is reported
as the section id `read` takes.
"""

from __future__ import annotations

import bisect
import re
import sqlite3
from dataclasses import dataclass, field


@dataclass
class GrepHit:
    key: str
    path: str
    anchor: str
    line_no: int
    line: str

    @property
    def ref(self) -> str:
        return self.path + (f"#{self.anchor}" if self.anchor else "")


@dataclass
class GrepResult:
    total: int = 0  # matching lines
    sections: int = 0  # distinct sections they fall in
    pages: int = 0
    hits: list[GrepHit] = field(default_factory=list)
    truncated_scan: bool = False


def grep(
    db: sqlite3.Connection, pattern: re.Pattern, keys: list[str], limit: int, page: int = 1, max_lines: int = 100_000
) -> GrepResult:
    res = GrepResult()
    lo, hi = limit * (page - 1), limit * page
    seen_sections: set[tuple[int, str]] = set()
    q = ",".join("?" * len(keys))
    for p in db.execute(f"SELECT id, key, path, md FROM pages WHERE key IN ({q}) ORDER BY key, id", keys):
        md = p["md"]
        secs = db.execute("SELECT anchor, start FROM sections WHERE page_id=? ORDER BY start", (p["id"],)).fetchall()
        starts = [s["start"] for s in secs]
        page_hit = False
        line_start = 0
        for line_no, line in enumerate(md.split("\n"), 1):
            if pattern.search(line):
                page_hit = True
                i = bisect.bisect_right(starts, line_start) - 1
                anchor = secs[i]["anchor"] if i >= 0 else ""
                seen_sections.add((p["id"], anchor))
                if lo <= res.total < hi:
                    res.hits.append(GrepHit(p["key"], p["path"], anchor, line_no, line.strip()))
                res.total += 1
                if res.total >= max_lines:
                    res.truncated_scan = True
                    break
            line_start += len(line) + 1
        res.pages += page_hit
        if res.truncated_scan:
            break
    res.sections = len(seen_sections)
    return res

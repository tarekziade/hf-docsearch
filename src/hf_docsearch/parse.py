"""Parse llms.txt / llms-full.txt and split Markdown pages into addressable sections."""

from __future__ import annotations

import re
from dataclasses import dataclass

LINK_RE = re.compile(r"^\s*-\s*\[(?P<title>[^\]]+)\]\((?P<url>https?://[^)\s]+\.md)\)(?::\s*(?P<summary>.*))?$")
VERSION_RE = re.compile(r"/docs/[^/]+/(?P<v>v\d+[^/]*|main)/")
FULL_RE = re.compile(r"\((?P<url>https?://[^)\s]+/llms-full\.txt)\)")


@dataclass
class PageRef:
    title: str
    url: str
    path: str
    summary: str
    group: str


def page_path(url: str) -> str:
    """https://huggingface.co/docs/trl/v1.20.0/sft_trainer.md -> sft_trainer"""
    m = re.match(r"https?://huggingface\.co/docs/[^/]+/(?:(?:v\d[^/]*|main)/)?(?:en/)?(?P<p>.+?)\.md$", url)
    return m["p"] if m else url


def parse_llms_txt(text: str) -> tuple[list[PageRef], str | None, str | None]:
    """Return (pages, version found in the links, llms-full.txt url if advertised)."""
    pages: list[PageRef] = []
    seen: set[str] = set()
    group = ""
    version = None
    full = None
    in_section_index = False
    for line in text.splitlines():
        if not full:
            m = FULL_RE.search(line)
            if m:
                full = m["url"]
                in_section_index = True
        if line.startswith("## "):
            group = line[3:].strip()
            in_section_index = False
            continue
        if in_section_index:  # the "text of each section in:" list links .txt, not pages
            continue
        m = LINK_RE.match(line)
        if not m or m["url"] in seen:
            continue
        seen.add(m["url"])
        if version is None:
            vm = VERSION_RE.search(m["url"])
            version = vm["v"] if vm else None
        pages.append(PageRef(m["title"].strip(), m["url"], page_path(m["url"]), (m["summary"] or "").strip(), group))
    return pages, version, full


def split_llms_full(text: str, urls: set[str]) -> dict[str, str]:
    """llms-full.txt concatenates pages as '### <title>\\n<url.md>\\n\\n<markdown>'. Split on known urls only."""
    lines = text.split("\n")
    starts: list[tuple[int, str]] = []
    for i in range(1, len(lines)):
        u = lines[i].strip()
        if u in urls and lines[i - 1].startswith("### "):
            starts.append((i - 1, u))
    out: dict[str, str] = {}
    for k, (i, u) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        out[u] = clean_page("\n".join(lines[i + 2 : end]))
    return out


def clean_page(md: str) -> str:
    lines = md.split("\n")
    # drop the "> Agents: ..." banner the .md endpoint prepends
    while lines and (not lines[0].strip() or lines[0].startswith("> Agents:")):
        lines.pop(0)
    return "\n".join(lines).rstrip() + "\n"


HEADING_RE = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<text>.+?)\s*#*\s*$")
ANCHOR_RE = re.compile(r"\[\[(?P<a>[^\]]+)\]\]")


def slugify(text: str) -> str:
    text = re.sub(r"`|\*|_{2,}|<[^>]+>", "", text).strip().lower()
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[^\w\- ]", "", text)
    return re.sub(r"\s", "-", text)


@dataclass
class Section:
    anchor: str
    title: str
    level: int  # 0 = preamble before the first heading
    path: str  # "Customization > Train adapters with PEFT"
    start: int  # char offsets into the page
    leaf_end: int  # up to the next heading of any level (what we index)
    end: int  # up to the next heading of the same or higher level (what `read` returns)


def sections(md: str) -> list[Section]:
    lines = md.split("\n")
    offsets = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln) + 1
    total = len(md)

    heads: list[tuple[int, int, str, str]] = []  # line idx, level, title, anchor
    fence = None
    for i, ln in enumerate(lines):
        s = ln.lstrip()
        if s.startswith(("```", "~~~")):
            marker = s[:3]
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
            continue
        if fence:
            continue
        m = HEADING_RE.match(ln)
        if not m:
            continue
        raw = m["text"]
        am = ANCHOR_RE.search(raw)
        title = ANCHOR_RE.sub("", raw).strip()
        anchor = am["a"] if am else slugify(title)
        heads.append((i, len(m["hashes"]), title, anchor))

    out: list[Section] = []
    used: dict[str, int] = {}
    if not heads or heads[0][0] > 0:
        first = offsets[heads[0][0]] if heads else total
        if md[:first].strip():
            out.append(Section("", "", 0, "", 0, first, first))
    stack: list[tuple[int, str]] = []
    for k, (i, level, title, anchor) in enumerate(heads):
        n = used.get(anchor, 0)
        used[anchor] = n + 1
        if n:
            anchor = f"{anchor}-{n}"
        start = offsets[i]
        leaf_end = offsets[heads[k + 1][0]] if k + 1 < len(heads) else total
        end = total
        for j in range(k + 1, len(heads)):
            if heads[j][1] <= level:
                end = offsets[heads[j][0]]
                break
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        path = " > ".join(t for lv, t in stack if lv > 1 or len(stack) == 1)
        out.append(Section(anchor, title, level, path, start, leaf_end, end))
    return out

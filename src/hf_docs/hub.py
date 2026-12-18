"""Search and read Hub entities: models, datasets, Spaces, papers."""

from __future__ import annotations

import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import net

KINDS = ("models", "datasets", "spaces", "papers")
PREFIX = {"models": "model", "datasets": "dataset", "spaces": "space", "papers": "paper"}


@dataclass
class HubHit:
    id: str  # read id: model:Qwen/Qwen3-8B, paper:2106.09685
    line: str


@dataclass
class HubResult:
    kind: str
    hits: list[HubHit]
    more: bool
    error: str | None = None


def _human(n: int | None) -> str:
    if not n:
        return "0"
    for unit, div in (("M", 1e6), ("k", 1e3)):
        if n >= div:
            return f"{n / div:.1f}{unit}"
    return str(n)


def _search_kind(kind: str, query: str, limit: int) -> HubResult:
    q = urllib.parse.quote(query)
    try:
        if kind == "papers":
            data, _ = net.get_json(f"/api/papers/search?q={q}&limit={limit + 1}", timeout=30)
            hits = []
            for item in data[:limit]:
                p = item.get("paper", item)
                year = str(p.get("publishedAt", ""))[:4]
                hits.append(
                    HubHit(
                        f"paper:{p['id']}", f"{' '.join(p.get('title', '').split())} ({year}, {p.get('upvotes', 0)}▲)"
                    )
                )
            return HubResult(kind, hits, len(data) > limit)
        data, hdrs = net.get_json(f"/api/{kind}?search={q}&limit={limit}&sort=downloads", timeout=30, auth=True)
        hits = []
        for item in data:
            bits = [item.get("pipeline_tag") or item.get("sdk") or ""]
            if "downloads" in item:
                bits.append(f"{_human(item.get('downloads'))} dl")
            bits.append(f"{_human(item.get('likes'))} likes")
            hits.append(HubHit(f"{PREFIX[kind]}:{item['id']}", " · ".join(b for b in bits if b)))
        return HubResult(kind, hits, 'rel="next"' in hdrs.get("link", ""))
    except Exception as e:  # a Hub hiccup must not hide the docs results
        return HubResult(kind, [], False, f"{type(e).__name__}: {e}")


def search(query: str, kinds: list[str], limit: int) -> list[HubResult]:
    with ThreadPoolExecutor(len(kinds) or 1) as ex:
        return list(ex.map(lambda k: _search_kind(k, query, limit), kinds))


def read(ref: str) -> tuple[str, str]:
    """Return (canonical url, markdown) for model:/dataset:/space:/paper: ids."""
    kind, _, name = ref.partition(":")
    if kind == "paper":
        url = f"https://huggingface.co/papers/{name}"
        return url, net.get_text(f"{url}.md", auth=True)
    prefix = {"model": "", "dataset": "datasets/", "space": "spaces/"}[kind]
    url = f"https://huggingface.co/{prefix}{name}"
    return url, net.get_text(f"/{prefix}{name}/raw/main/README.md", auth=True)

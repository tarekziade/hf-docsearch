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


QUANT_TAGS = ("gguf", "mlx", "gptq", "awq", "exl2", "fp8", "4-bit", "8-bit", "bitsandbytes")
RELATIONS = ("quantized", "finetune", "adapter", "merge")
MODEL_POOL = 100  # models fetched per search, then re-ranked


def _base_models(tags: list[str]) -> tuple[str | None, str | None]:
    """(relation, base id) from the Hub's base_model:[relation:]<id> tags."""
    rel = base = None
    for t in tags:
        if not t.startswith("base_model:"):
            continue
        rest = t.removeprefix("base_model:")
        head, _, tail = rest.partition(":")
        if head in RELATIONS and tail:
            rel, base = head, tail
        elif base is None:
            base = rest
    return rel, base


def original_orgs(items: list[dict], top: int = 2) -> list[str]:
    """Organizations owning the repos that other results are built on, most-referenced first."""
    ids = {it["id"] for it in items}
    count: dict[str, int] = {}
    for it in items:
        base = _base_models(it.get("tags") or [])[1]
        if base and base in ids and "/" in base:
            org = base.split("/")[0]
            count[org] = count.get(org, 0) + 1
    return sorted(count, key=lambda o: -count[o])[:top]


def rank_models(items: list[dict], limit: int) -> list[HubHit]:
    """Originals first, then fine-tunes, then quantized copies; downloads order within each group.

    Sorting by downloads alone puts repackaged GGUF/MLX copies above the checkpoint they come from
    (unsloth/Qwen3.8-27B-GGUF above Qwen/Qwen3.8-27B), and those cannot be fine-tuned. A repo the
    other results name as their base model, and that has no base model itself, is an original;
    so is any other repo without a base model from the same organization (Qwen/Qwen3.8-2.4T-A95B
    next to Qwen/Qwen3.8-27B, even when nothing in the results is built on it).
    """
    info = {}
    refs: dict[str, int] = {}
    for it in items:
        tags = it.get("tags") or []
        rel, base = _base_models(tags)
        quant = [t for t in QUANT_TAGS if t in tags] or (["quantized"] if rel == "quantized" else [])
        info[it["id"]] = (rel, base, quant)
        if base:
            refs[base] = refs.get(base, 0) + 1

    orgs = original_orgs(items)

    def line(it: dict) -> str:
        rel, base, quant = info[it["id"]]
        bits = [it.get("pipeline_tag") or ""]
        if "downloads" in it:
            bits.append(f"{_human(it.get('downloads'))} dl")
        bits.append(f"{_human(it.get('likes'))} likes")
        if quant:
            bits.append(f"quantized ({', '.join(quant)}): for inference, not training")
        elif rel and base:
            bits.append(f"{rel} of {base}")
        if refs.get(it["id"]):
            n = refs[it["id"]]
            bits.append(f"base model of {n} matching repo{'s' if n > 1 else ''}")
        return " · ".join(b for b in bits if b)

    def group(it: dict) -> int:
        rel, base, quant = info[it["id"]]
        if quant:
            return 3
        if not base and (refs.get(it["id"]) or it["id"].split("/")[0] in orgs):
            return 0
        return 2 if base else 1

    ranked = sorted(items, key=lambda it: (group(it), -(it.get("downloads") or 0)))
    return [HubHit(f"model:{it['id']}", line(it)) for it in ranked[:limit]]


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
        if kind == "models":
            n = max(limit, MODEL_POOL)
            fields = "".join(f"&expand[]={f}" for f in ("downloads", "likes", "pipeline_tag", "tags"))
            data, hdrs = net.get_json(f"/api/models?search={q}&limit={n}&sort=downloads{fields}", timeout=30, auth=True)
            seen = {it["id"] for it in data}
            for org in original_orgs(data):  # the originals' siblings, even when nothing builds on them
                url = f"/api/models?author={urllib.parse.quote(org)}&search={q}&limit=50&sort=downloads{fields}"
                data += [it for it in net.get_json(url, timeout=30, auth=True)[0] if it["id"] not in seen]
                seen = {it["id"] for it in data}
            more = len(data) > limit or 'rel="next"' in hdrs.get("link", "")
            return HubResult(kind, rank_models(data, limit), more)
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

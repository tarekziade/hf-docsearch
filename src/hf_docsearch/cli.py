"""hf docsearch: search and read huggingface.co/docs (and the Hub) from an agent's shell.

Principles:
  * search returns pointers (ids), read returns the exact Markdown, never a summary;
  * docs match the library versions installed in the project's environment;
  * every list says how much it left out, every cut says where it cut, a miss says so.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
from pathlib import Path

from . import __version__, embed, hub, net, shards
from .env import Env, detect
from .grep import grep as run_grep
from .index import Resolved, available_libs, connect, ensure, resolve
from .search import search as run_search

DEFAULT_LIBS = ["transformers", "huggingface_hub", "datasets", "trl", "peft", "accelerate", "diffusers"]
ALWAYS = ["hub"]  # the Hub docs are unversioned and relevant to every project

AGENT_INSTRUCTIONS = """\
## Hugging Face docs

Do not answer Hugging Face API questions (transformers, trl, peft, datasets, diffusers,
huggingface_hub, the Hub, ...) from memory: these APIs move fast. Look them up:

    hf docsearch search "<what you need>"          # ranked section ids, for the versions installed here
    hf docsearch read <id>                         # the exact Markdown of that section
    hf docsearch read <lib>/<page> --toc           # a page's sections and their sizes
    hf docsearch grep '<regex>'                    # exact patterns (argument names, error messages)

Search matches words and meaning: results say how many sections match, which match only some
terms, and which are only close in meaning; reads say where they were cut;
follow the printed `next:` / `continue:` commands instead of guessing URLs.
"""


# ---------------------------------------------------------------- library selection


def parse_lib_args(values: list[str]) -> dict[tuple[str, str | None], None]:
    """Ordered (lib, pinned version) pairs: `trl,trl==1.19.0` asks for two versions of trl."""
    out: dict[tuple[str, str | None], None] = {}
    for v in values:
        for item in v.split(","):
            item = item.strip()
            if not item:
                continue
            name, ver = (re.split(r"==|@", item, maxsplit=1) + [""])[:2]
            out[(name.strip(), ver.strip() or None)] = None
    return out


def select(
    db, args, use_env: bool = True, use_shards: bool = True, skip: set[str] | None = None
) -> tuple[list[Resolved], str, list[str]]:
    env = detect(explicit=args.venv) if use_env else Env(source="--latest", path=None)
    notes: list[str] = []
    wanted: dict[tuple[str, str | None], str | None] = {}  # (lib, pinned) -> installed
    explicit = parse_lib_args(args.lib or [])
    if explicit:
        for lib, ver in explicit:
            wanted[(lib, ver)] = env.packages.get(lib)
        origin = f"--lib; versions from {env.source}" if env.found else "--lib"
    else:
        if args.all_libs:
            for d in available_libs():
                wanted[(d["id"], None)] = env.packages.get(d["id"])
        elif env.packages:
            for lib, ver in env.packages.items():
                wanted[(lib, None)] = ver
        else:
            for lib in DEFAULT_LIBS:
                wanted[(lib, None)] = None
            notes.append(
                "no Python environment with HF libraries found here: latest docs of the default libraries "
                "(run from the project folder, or pass --venv PATH or --lib transformers==X)"
            )
        for lib in ALWAYS:
            wanted.setdefault((lib, None), None)
        origin = f"detected from {env.source}" if env.packages else "defaults"
    resolved = []
    for (lib, pinned), installed in wanted.items():
        try:
            r = resolve(db, lib, installed, pinned)
        except net.NotFound:
            notes.append(f"{lib}: no llms.txt under huggingface.co/docs/{lib}; skipped")
            continue
        if r.note:
            notes.append(r.note)
        if all(x.key != r.key for x in resolved):
            resolved.append(r)
    for r in resolved:
        if skip and r.key in skip:
            continue
        try:
            ensure(db, r, refresh=getattr(args, "refresh", False), use_shards=use_shards)
        except Exception as e:  # noqa: BLE001 - one library failing must not hide the others
            notes.append(f"{r.label}: could not index ({type(e).__name__}: {e})")
    return resolved, origin, notes


# ---------------------------------------------------------------- output helpers


def kb(n: int) -> str:
    return f"{n / 1024:.1f} KB" if n >= 1024 else f"{n} B"


class Budget:
    """Accumulates output blocks up to --max-chars, and remembers what it dropped."""

    def __init__(self, max_chars: int | None):
        self.max = max_chars
        self.parts: list[str] = []
        self.used = 0
        self.dropped = 0

    def add(self, block: str, reserve: int = 160) -> bool:
        if self.max is not None and self.used + len(block) + reserve > self.max:
            self.dropped += 1
            return False
        self.parts.append(block)
        self.used += len(block)
        return True

    def text(self) -> str:
        return "".join(self.parts)


def display_id(key: str, ref: str, default_keys: set[str]) -> str:
    lib, _, ver = key.partition("@")
    if key in default_keys or ver == "latest":
        return f"{lib}/{ref}"
    return f"{lib}@{ver.lstrip('v')}/{ref}"


# ---------------------------------------------------------------- commands


def cmd_search(args) -> int:
    db = connect()
    resolved, origin, notes = select(db, args)
    keys = [r.key for r in resolved]
    res = (
        run_search(db, args.query, keys, args.limit, args.page, meaning=not args.words_only)
        if "docs" in args.scope
        else None
    )
    hub_kinds = [k for k in hub.KINDS if k in args.scope]
    hub_res = hub.search(args.query, hub_kinds, args.hub_limit) if hub_kinds else []
    labels = {r.key: r.label for r in resolved}
    default_keys = {r.key for r in resolved if not r.pinned}  # ids `read` resolves the same way

    if args.json:
        out = {
            "query": args.query,
            "libraries": [
                {"lib": r.lib, "docs_version": r.version, "installed": r.installed, "latest": r.latest}
                for r in resolved
            ],
            "origin": origin,
            "notes": notes,
        }
        if res:
            out["docs"] = {
                "terms": res.terms,
                "total": res.total,
                "total_matching_all_terms": res.total_all,
                "close_in_meaning_only": res.by_meaning,
                "libraries_searched_by_words_only": res.words_only,
                "meaning_search_error": res.meaning_error,
                "page": args.page,
                "results": [
                    {
                        "id": display_id(h.key, h.ref, default_keys),
                        "library": labels.get(h.key, h.key),
                        "title": h.hpath or h.title,
                        "url": h.url,
                        "chars": h.size,
                        "snippet": h.snippet,
                        "missing_terms": h.missing,
                        "close_in_meaning": h.by_meaning,
                        "deprecation": h.deprecated,
                    }
                    for h in res.hits
                ],
                "suggestions": res.suggestions,
                "matches_in_other_indexed_libraries": res.elsewhere,
            }
        out["hub"] = [
            {
                "kind": h.kind,
                "results": [{"id": x.id, "info": x.line} for x in h.hits],
                "more": h.more,
                "error": h.error,
            }
            for h in hub_res
        ]
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return 0

    b = Budget(args.max_chars)
    b.add(" · ".join(r.label for r in resolved) + f"   ({origin})\n", reserve=0)
    for n in notes:
        b.add(f"note: {n}\n", reserve=0)
    if res is not None:
        if res.words_only and len(res.words_only) < len(keys):
            words = ", ".join(labels.get(k, k).split(" (")[0] for k in res.words_only)
            b.add(f"note: {words} searched by words only (indexed without vectors)\n", reserve=0)
        if res.meaning_error:
            b.add(f"note: search by meaning unavailable ({res.meaning_error}); words only\n", reserve=0)
        b.add("\n", reserve=0)
        if res.total == 0:
            b.add(f"no docs section matches any of: {' '.join(res.terms)}\n", reserve=0)
            for s in res.suggestions:
                b.add(f"  did you mean: {s}\n", reserve=0)
            if res.elsewhere:
                b.add(
                    "  matches in other indexed docs: "
                    + ", ".join(f"{k} ({n})" for k, n in res.elsewhere.items())
                    + "\n"
                )
            b.add("  try: fewer or different words · --all-libs · --lib <name> · --scope models,papers\n")
            if res.hits:
                b.add("closest sections by meaning:\n", reserve=0)
        elif len(res.terms) > 1 and res.total_all == 0:
            b.add(f"no section matches all of: {' '.join(res.terms)} · best partial matches:\n", reserve=0)
        start = args.limit * (args.page - 1)
        for i, h in enumerate(res.hits, start + 1):
            hid = display_id(h.key, h.ref, default_keys)
            lib_tag = labels.get(h.key, h.key).split(" (")[0]
            block = f"{i:>2} {hid}   [{lib_tag}]  {kb(h.size)}\n"
            if h.hpath:
                block += f"   § {h.hpath}\n"
            block += f"   {h.snippet[:220]}\n"
            if h.missing and len(h.missing) == len(res.terms):
                block += "   (no query term here; close in meaning)\n"
            elif h.missing:
                block += f"   (partial: no '{' '.join(h.missing)}')\n"
            if h.deprecated:
                block += f"   ⚠ deprecation: {h.deprecated}\n"
            if not b.add(block):
                break
        listed = res.total + res.by_meaning
        if listed:
            shown_to = start + len(res.hits) - b.dropped
            shown = f"showing {start + 1}–{shown_to}"
            if len(res.terms) > 1 and res.total_all == 0:
                line = f"no section has all terms; {res.total:,} have some · {shown}"
            elif len(res.terms) > 1:
                has = "section has" if res.total_all == 1 else "sections have"
                line = f"{res.total_all:,} {has} all terms"
                if res.total > res.total_all:
                    line += f"; {res.total - res.total_all:,} more have some (marked partial)"
                line += f" · {shown}"
            elif res.total:
                line = f"{res.total:,} section{'s' if res.total != 1 else ''} match · {shown}"
            else:
                line = shown
            if res.by_meaning:
                line = line.replace(" · showing", f"; {res.by_meaning} more only close in meaning · showing", 1)
            if b.dropped:
                line += f" · {b.dropped} cut by --max-chars"
            if shown_to < listed:
                line += f" · next: --page {args.page + 1}"
            b.add(line + " · read: hf docsearch read <id>\n", reserve=0)
    for h in hub_res:
        if h.error:
            b.add(f"\n{h.kind}: unavailable ({h.error})\n", reserve=0)
            continue
        if not h.hits:
            b.add(f"\n{h.kind}: none match '{args.query}'\n", reserve=0)
            continue
        block = f"\n{h.kind}:\n" + "".join(f"   {x.id}   {x.line}\n" for x in h.hits)
        block += f"   {'more: --scope ' + h.kind + ' --hub-limit N' if h.more else 'no more'}\n"
        if not b.add(block):
            b.add(f"\n{h.kind}: {len(h.hits)} results cut by --max-chars\n", reserve=0)
    sys.stdout.write(b.text())
    return 0 if (res is None or res.hits or any(h.hits for h in hub_res)) else 1


def _find_page(db, lib: str, path: str, keys: list[str]):
    for k in keys:
        row = db.execute("SELECT * FROM pages WHERE key=? AND path=?", (k, path)).fetchone()
        if row:
            return row
    return None


def cmd_read(args) -> int:
    ref = args.id
    if re.match(r"^(model|dataset|space|paper):", ref):
        try:
            url, text = hub.read(ref)
        except net.NotFound:
            print(f"not found: {ref}", file=sys.stderr)
            return 1
        return emit(args, f"{ref} · {url}", text, ref)

    m = re.match(r"^(?P<lib>[\w.\-]+)(?:@(?P<ver>[^/]+))?/(?P<path>[^#]+?)(?:\.md)?(?:#(?P<anchor>.*))?$", ref)
    if not m:
        print(f"bad id: {ref!r}; expected <lib>[@version]/<page>[#anchor] or model:/dataset:/space:/paper:<id>",
              file=sys.stderr)  # fmt: skip
        return 2
    db = connect()
    args.lib = [m["lib"] + (f"=={m['ver']}" if m["ver"] else "")]
    args.all_libs = False
    resolved, _, notes = select(db, args)
    if not resolved:
        print("\n".join(notes) or f"unknown library {m['lib']}", file=sys.stderr)
        return 1
    r = resolved[0]
    page = _find_page(db, r.lib, m["path"], [r.key])
    if page is None:
        paths = [row["path"] for row in db.execute("SELECT path FROM pages WHERE key=?", (r.key,))]
        close = difflib.get_close_matches(m["path"], paths, n=5, cutoff=0.5)
        print(f"no page '{m['path']}' in {r.label} ({len(paths)} pages)", file=sys.stderr)
        if close:
            print("closest: " + ", ".join(f"{r.lib}/{c}" for c in close), file=sys.stderr)
        return 1
    secs = db.execute("SELECT * FROM sections WHERE page_id=? ORDER BY start", (page["id"],)).fetchall()
    md = page["md"]
    html = page["url"].removesuffix(".md")
    if args.toc:
        lines = [f"{r.label} · {m['path']} · {len(secs)} sections · {kb(len(md))} · {html}"]
        for s in secs:
            if s["level"] == 0:
                continue
            lines.append(f"{'  ' * (s['level'] - 1)}#{s['anchor']}  {s['title']}  ({kb(s['end_'] - s['start'])})")
        print("\n".join(lines))
        return 0
    anchor = m["anchor"]
    if anchor:
        sec = next((s for s in secs if s["anchor"] == anchor), None)
        if sec is None:
            close = difflib.get_close_matches(anchor, [s["anchor"] for s in secs], n=5, cutoff=0.4)
            print(f"no section #{anchor} in {r.lib}/{m['path']}; see: hf docsearch read {r.lib}/{m['path']} --toc",
                  file=sys.stderr)  # fmt: skip
            if close:
                print("closest: " + ", ".join(f"#{c}" for c in close), file=sys.stderr)
            return 1
        text = md[sec["start"] : sec["end_"]]
        html += f"#{anchor}"
    else:
        text = md
    for n in notes:
        print(f"note: {n}", file=sys.stderr)
    return emit(args, f"{r.label} · {m['path']}{'#' + anchor if anchor else ''} · {html}", text, ref)


def emit(args, header: str, text: str, ref: str) -> int:
    total = len(text)
    start = max(0, min(args.offset, total))
    end = total
    if args.max_chars is not None and total - start > args.max_chars:
        end = start + args.max_chars
        nl = text.rfind("\n", start, end)
        if nl > start + args.max_chars // 2:
            end = nl + 1
    body = text[start:end]
    if args.json:
        print(json.dumps({"id": ref, "header": header, "start": start, "end": end, "total": total, "markdown": body},
                         ensure_ascii=False))  # fmt: skip
        return 0
    print(f"<!-- {header} · chars {start}–{end} of {total} -->")
    sys.stdout.write(body if body.endswith("\n") else body + "\n")
    if end < total:
        print(f"<!-- cut at char {end} of {total} · continue: hf docsearch read {ref} --offset {end}"
              + (f" --max-chars {args.max_chars}" if args.max_chars else "") + " -->")  # fmt: skip
    return 0


def cmd_grep(args) -> int:
    try:
        pattern = re.compile(args.pattern, re.IGNORECASE if args.ignore_case else 0)
    except re.error as e:
        print(f"bad regex: {e}", file=sys.stderr)
        return 2
    db = connect()
    resolved, origin, notes = select(db, args)
    keys = [r.key for r in resolved]
    default_keys = {r.key for r in resolved if not r.pinned}
    res = run_grep(db, pattern, keys, args.limit, args.page)
    if args.json:
        print(json.dumps({
            "pattern": args.pattern, "libraries": [r.key for r in resolved], "notes": notes,
            "total_lines": res.total, "sections": res.sections, "pages": res.pages,
            "scan_truncated": res.truncated_scan,
            "results": [{"id": display_id(h.key, h.ref, default_keys), "line": h.line_no, "text": h.line}
                        for h in res.hits],
        }, indent=1, ensure_ascii=False))  # fmt: skip
        return 0 if res.total else 1
    b = Budget(args.max_chars)
    b.add(" · ".join(r.label for r in resolved) + f"   ({origin})\n", reserve=0)
    for n in notes:
        b.add(f"note: {n}\n", reserve=0)
    if not res.total:
        b.add(
            f"\nno line matches /{args.pattern}/"
            + ("" if args.ignore_case else " (case-sensitive; -i to ignore case)")
            + "\n",
            reserve=0,
        )
        sys.stdout.write(b.text())
        return 1
    b.add("\n", reserve=0)
    start = args.limit * (args.page - 1)
    for i, h in enumerate(res.hits, start + 1):
        if not b.add(f"{i:>3} {display_id(h.key, h.ref, default_keys)}  L{h.line_no}: {h.line[:200]}\n"):
            break
    shown_to = start + len(res.hits) - b.dropped
    more = "+" if res.truncated_scan else ""
    line = f"showing {start + 1}–{shown_to} of {res.total}{more} lines in {res.sections} sections ({res.pages} pages)"
    if b.dropped:
        line += f" · {b.dropped} cut by --max-chars"
    if shown_to < res.total:
        line += f" · next: --page {args.page + 1}"
    b.add(line + " · read: hf docsearch read <id>\n", reserve=0)
    sys.stdout.write(b.text())
    return 0


def cmd_export(args) -> int:
    """Build shards for the prebuilt-index bucket (the daily job runs this)."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    db = connect()
    previous = {}
    if args.previous:
        try:
            previous, _ = net.get_json(args.previous, timeout=60)
        except net.NotFound:
            print(f"note: no previous manifest at {args.previous}; starting a new one", file=sys.stderr)
    # released docs never change: a vX.Y.Z already published is not fetched again (--rebuild to force)
    released = {k: e for k, e in previous.get("shards", {}).items() if k.partition("@")[2].startswith("v")}
    published = set() if args.rebuild else set(released)
    # ... but one published without vectors (or with another model's) gets them: its own shard is
    # pulled back from the bucket, vectors are computed here, and it is published again
    upgrade = [] if args.rebuild else [k for k, e in released.items() if e.get("embed") != embed.TAG]
    resolved, _, notes = select(db, args, use_env=False, use_shards=False, skip=published)  # docs server only
    for n in notes:
        print(f"note: {n}", file=sys.stderr)
    entries = {}
    kept = [r.key for r in resolved if r.key in published]
    if kept:
        print(f"{len(kept)} released versions already published; not rebuilt")
    if upgrade:
        if not embed.has_numpy():
            print("error: adding vectors needs numpy", file=sys.stderr)
            return 1
        print(f"{len(upgrade)} published versions have no vectors; adding them from their shards")
    todo = [r for r in resolved if r.key not in published]
    for key in upgrade:
        lib, _, version = key.partition("@")
        r = Resolved(lib, version, None, None)
        try:
            ensure(db, r, use_shards=True)
        except Exception as e:  # noqa: BLE001 - keep the previous shard listed
            print(f"note: {key}: could not add vectors ({type(e).__name__}: {e})", file=sys.stderr)
            continue
        todo.append(r)
    for r in todo:
        row = db.execute("SELECT pages FROM libs WHERE key=?", (r.key,)).fetchone()
        if row is None:
            continue  # failed to index; reported in notes
        if not row["pages"]:
            print(f"note: {r.key}: 0 pages fetched; not published", file=sys.stderr)
            continue  # an empty shard would look like a valid, empty index to clients
        entries[r.key] = e = shards.export(db, r.key, out)
        print(f"{r.key:<36} {e['pages']:>5} pages  {e['size'] / 1e6:6.2f} MB  {e['sha256'][:12]}")
    m = shards.write_manifest(out, entries, previous)
    print(f"manifest: {len(m['shards'])} shards ({len(entries)} built now) -> {out / 'manifest.json'}")
    failed = [n for n in notes if "could not index" in n]
    if failed and os.environ.get("GITHUB_ACTIONS"):
        print(
            f"::warning::{len(failed)} of {len(resolved)} libraries could not be indexed; their previous shards stay listed"
        )
    # a partial build still publishes: the manifest keeps every previous entry, so nothing is lost
    return 0 if m["shards"] else 1


def cmd_libs(args) -> int:
    env = detect(explicit=args.venv)
    db = connect()
    print(f"environment: {env.source}" + (f" ({env.path})" if env.path and str(env.path) != env.source else ""))
    for lib, v in sorted(env.packages.items()):
        print(f"  {lib} {v}")
    if not env.packages:
        print("  (no HF libraries found)")
    print("\nindexed:")
    rows = db.execute("SELECT * FROM libs ORDER BY key").fetchall()
    for r in rows:
        print(f"  {r['key']:<32} {r['pages']:>5} pages  ({r['source']})")
    if not rows:
        print("  (nothing yet: the first search indexes what it needs)")
    b = shards.base()
    print(f"\nprebuilt index: {b or 'disabled ($HF_DOCSEARCH_BUCKET is empty)'}")
    if b:
        print(f"  {len(shards.manifest(db).get('shards', {}))} shards listed")
    print(f"cache: {net.cache_dir()}")
    if args.available:
        print("\navailable on huggingface.co/docs:")
        print("  " + " ".join(d["id"] for d in available_libs()))
    return 0


def cmd_index(args) -> int:
    db = connect()
    resolved, _, notes = select(db, args)
    for n in notes:
        print(f"note: {n}", file=sys.stderr)
    for r in resolved:
        row = db.execute("SELECT pages, source FROM libs WHERE key=?", (r.key,)).fetchone()
        print(f"{r.label:<40} {row['pages'] if row else 0:>5} pages" + (f"  ({row['source']})" if row else ""))
    return 0


def cmd_instructions(args) -> int:
    sys.stdout.write(AGENT_INSTRUCTIONS)
    return 0


# ---------------------------------------------------------------- argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hf docsearch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--version", action="version", version=f"hf-docsearch {__version__}")
    sub = p.add_subparsers(dest="cmd")

    def lib_opts(sp):
        sp.add_argument(
            "--lib",
            action="append",
            metavar="LIB[==VER]",
            help="libraries to use (repeatable, comma-separated); default: those installed in the env",
        )
        sp.add_argument(
            "--all-libs", action="store_true", help="every library on huggingface.co/docs (slow first time)"
        )
        sp.add_argument("--venv", metavar="PATH", help="project environment (default: $VIRTUAL_ENV, ./.venv, …)")
        sp.add_argument("--refresh", action="store_true", help="re-fetch unversioned docs now")  # fmt: skip

    s = sub.add_parser("search", help="ranked section ids for a query, across docs and the Hub")
    s.add_argument("query")
    lib_opts(s)
    s.add_argument("-n", "--limit", type=int, default=5)
    s.add_argument("--page", type=int, default=1)
    s.add_argument(
        "--scope",
        default="docs,models",
        help="comma list of: docs, models, datasets, spaces, papers (default: docs,models)",
    )
    s.add_argument("--hub-limit", type=int, default=3)
    s.add_argument("--words-only", action="store_true", help="match words only; skip search by meaning")
    s.add_argument("--max-chars", type=int, default=4000, help="output budget (default 4000; 0 = unlimited)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_search)

    r = sub.add_parser("read", help="exact Markdown of a docs section/page, model card, dataset card or paper")
    r.add_argument("id", help="trl/sft_trainer#train-adapters-with-peft · trl@1.19.0/sft_trainer · model:Qwen/Qwen3-8B")
    r.add_argument("--toc", action="store_true", help="list the page's sections instead of reading it")
    r.add_argument("--max-chars", type=int, default=12000, help="default 12000; 0 = unlimited")
    r.add_argument("--offset", type=int, default=0, help="continue a cut read from this char")
    r.add_argument("--venv", metavar="PATH")
    r.add_argument("--json", action="store_true")
    r.set_defaults(func=cmd_read, refresh=False)

    lb = sub.add_parser("libs", help="what was detected in the environment and what is indexed")
    lb.add_argument("--venv", metavar="PATH")
    lb.add_argument("--available", action="store_true", help="also list every library on huggingface.co/docs")
    lb.set_defaults(func=cmd_libs)

    ix = sub.add_parser("index", help="build (or --refresh) the local index ahead of time")
    lib_opts(ix)
    ix.set_defaults(func=cmd_index)

    g = sub.add_parser("grep", help="regex over the exact Markdown; hits are section ids")
    g.add_argument("pattern", help="Python regex, matched line by line")
    lib_opts(g)
    g.add_argument("-i", "--ignore-case", action="store_true")
    g.add_argument("-n", "--limit", type=int, default=20)
    g.add_argument("--page", type=int, default=1)
    g.add_argument("--max-chars", type=int, default=4000, help="output budget (default 4000; 0 = unlimited)")
    g.add_argument("--json", action="store_true")
    g.set_defaults(func=cmd_grep)

    ex = sub.add_parser("export", help="(maintainers) build prebuilt-index shards + manifest into a folder")
    ex.add_argument("out", help="output folder, synced to the bucket afterwards")
    lib_opts(ex)
    ex.add_argument("--previous", metavar="URL", help="manifest to merge into (keeps older versions listed)")
    ex.add_argument("--rebuild", action="store_true", help="rebuild released versions already in --previous")
    ex.set_defaults(func=cmd_export, venv=None)

    ai = sub.add_parser("agent-instructions", help="print a snippet for AGENTS.md / CLAUDE.md")
    ai.set_defaults(func=cmd_instructions)
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    if not getattr(args, "func", None):
        p.print_help()
        print("\n" + AGENT_INSTRUCTIONS)
        return 0
    if hasattr(args, "scope"):
        args.scope = [s.strip() for s in args.scope.split(",") if s.strip()]
    if getattr(args, "max_chars", None) == 0:
        args.max_chars = None
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())

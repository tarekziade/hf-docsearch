"""Tiny HTTP layer (stdlib only) with an on-disk cache directory."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__

BASE = "https://huggingface.co"
UA = f"hf-docs/{__version__} (hf CLI extension)"


def cache_dir() -> Path:
    root = os.environ.get("HF_DOCS_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "hf-docs"
    )
    p = Path(root)
    p.mkdir(parents=True, exist_ok=True)
    return p


class NotFound(Exception):
    pass


def get(url: str, *, timeout: float = 60.0, auth: bool = False) -> tuple[bytes, dict[str, str]]:
    if url.startswith("/"):
        url = BASE + url
    headers = {"User-Agent": UA}
    token = os.environ.get("HF_TOKEN")
    if auth and token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ctype = r.headers.get("Content-Type", "")
            body = r.read()
            hdrs = {k.lower(): v for k, v in r.headers.items()}
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise NotFound(url) from None
        raise
    # huggingface.co answers some misses with an HTML 404 page under a 200-ish redirect chain
    if url.endswith((".txt", ".md")) and "text/html" in ctype:
        raise NotFound(url)
    return body, hdrs


def get_text(url: str, **kw) -> str:
    return get(url, **kw)[0].decode("utf-8", errors="replace")


def get_json(url: str, **kw):
    body, hdrs = get(url, **kw)
    return json.loads(body), hdrs

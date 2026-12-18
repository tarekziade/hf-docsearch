"""Tiny HTTP layer (stdlib only), plus the cache folder and token lookup `huggingface_hub` uses."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__

BASE = "https://huggingface.co"
UA = f"hf-docsearch/{__version__} (hf CLI extension)"


def hf_home() -> Path:
    default = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    return Path(os.environ.get("HF_HOME") or default).expanduser()


def cache_dir() -> Path:
    """Same place as `huggingface_hub.cached_assets_path("hf-docsearch")`: a folder this extension owns."""
    root = os.environ.get("HF_DOCSEARCH_CACHE")
    if root:
        p = Path(root).expanduser()
    else:
        assets = os.environ.get("HF_ASSETS_CACHE") or hf_home() / "assets"
        p = Path(assets).expanduser() / "hf-docsearch" / "default"
    p.mkdir(parents=True, exist_ok=True)
    return p


def token() -> str | None:
    """$HF_TOKEN, else the file `hf auth login` writes (what `huggingface_hub.get_token()` reads)."""
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if t:
        return t.strip()
    path = Path(os.environ.get("HF_TOKEN_PATH") or hf_home() / "token").expanduser()
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


class NotFound(Exception):
    pass


class NotModified(Exception):
    """A conditional request (If-None-Match) found the resource unchanged."""


def get(
    url: str, *, timeout: float = 60.0, auth: bool = False, etag: str | None = None
) -> tuple[bytes, dict[str, str]]:
    if url.startswith("/"):
        url = BASE + url
    if url.startswith("file://"):  # local mirror of the prebuilt index (tests, offline use)
        try:
            return Path(url[7:]).read_bytes(), {}
        except FileNotFoundError:
            raise NotFound(url) from None
    headers = {"User-Agent": UA}
    tok = token() if auth else None
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    if etag:
        headers["If-None-Match"] = etag
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ctype = r.headers.get("Content-Type", "")
            body = r.read()
            hdrs = {k.lower(): v for k, v in r.headers.items()}
    except urllib.error.HTTPError as e:
        if e.code == 304:
            raise NotModified(url) from None
        if e.code == 404:
            raise NotFound(url) from None
        raise
    # huggingface.co answers some misses with an HTML 404 page
    if url.endswith((".txt", ".md")) and "text/html" in ctype:
        raise NotFound(url)
    return body, hdrs


def get_text(url: str, **kw) -> str:
    return get(url, **kw)[0].decode("utf-8", errors="replace")


def get_json(url: str, **kw):
    body, hdrs = get(url, **kw)
    return json.loads(body), hdrs

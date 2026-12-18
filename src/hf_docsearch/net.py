"""Tiny HTTP layer (stdlib only), plus the cache folder and token lookup `huggingface_hub` uses."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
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


RETRIES = 5
MIN_INTERVAL = float(os.environ.get("HF_DOCSEARCH_MIN_INTERVAL", "0"))  # seconds between requests (the daily job paces)
_last_request = 0.0
_pace_lock = threading.Lock()


def _pace() -> None:
    """Space requests MIN_INTERVAL apart across threads (each caller reserves its own slot)."""
    global _last_request
    with _pace_lock:
        slot = max(time.time(), _last_request + MIN_INTERVAL)
        _last_request = slot
    time.sleep(max(0.0, slot - time.time()))


def _retry_after(e: urllib.error.HTTPError, attempt: int) -> float:
    """Server-advised wait: Retry-After, else the reset in RateLimit ("...;r=0;t=37"), else exponential."""
    ra = e.headers.get("Retry-After") if e.headers else None
    if ra and ra.strip().isdigit():
        return min(float(ra), 300.0)
    m = re.search(r"\bt=(\d+)", (e.headers.get("RateLimit") or "") if e.headers else "")
    if m:
        return min(float(m[1]) + 1, 300.0)
    return min(2.0 ** (attempt + 1), 60.0)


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
    # huggingface.co rate-limits anonymous clients per IP; a token (when there is one) raises the limit
    tok = token() if (auth or url.startswith(BASE)) else None
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    if etag:
        headers["If-None-Match"] = etag
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(RETRIES + 1):
        if MIN_INTERVAL:
            _pace()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                ctype = r.headers.get("Content-Type", "")
                body = r.read()
                hdrs = {k.lower(): v for k, v in r.headers.items()}
            break
        except urllib.error.HTTPError as e:
            if e.code == 304:
                raise NotModified(url) from None
            if e.code == 404:
                raise NotFound(url) from None
            if e.code == 401 and tok and not auth and "Authorization" in headers:
                # docs are public: a stale or narrowly scoped token must not break them
                del headers["Authorization"]
                req = urllib.request.Request(url, headers=headers)
                continue
            if e.code in (429, 502, 503, 504) and attempt < RETRIES:
                wait = _retry_after(e, attempt)
                print(f"hf-docsearch: HTTP {e.code} from {url.split('?')[0]}; retrying in {wait:.0f}s", file=sys.stderr)
                time.sleep(wait)
                continue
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

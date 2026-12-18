"""Search by meaning, with no dependencies: a static embedding model in pure Python.

minishlab/potion-base-8M (model2vec) embeds text as the mean of one 256-d vector per WordPiece
token, so it needs no torch: a vocabulary file and a 30 MB lookup table, downloaded once and
pinned by revision and sha256. Queries are embedded in pure Python (a few ms). Section vectors
are computed with numpy when it is installed (the daily job that builds the shards has it);
without numpy, a locally built library has no vectors and search says so.

On 60 blind questions over trl, peft and transformers, merging this with BM25 (reciprocal rank
fusion) found the right section in the top 10 for 46 against BM25's 43, MRR@10 0.61 against 0.51.

Vectors are stored as 256 int8 values plus a float16 scale (258 bytes a section).
"""

from __future__ import annotations

import hashlib
import json
import struct
import unicodedata
from array import array
from functools import lru_cache
from pathlib import Path

from . import net

MODEL = "minishlab/potion-base-8M"
REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
FILES = {  # name -> sha256
    "vocab.txt": "1394523a67ddd404a825428018c0582a6998bcfa044ecbcbf1f4d71adb94c61c",
    "model.safetensors": "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
}
DIM = 256
MAX_TOKENS = 512
TEXT_CHARS = 1500  # of a section's own text, after its heading path
RECORD = DIM + 2  # int8 values + float16 scale
TAG = f"{MODEL}@{REVISION[:12]}"  # what vectors were made with; shards and the index record it


def section_text(hpath: str | None, leaf: str) -> str:
    return (hpath or "") + "\n" + leaf[:TEXT_CHARS]


# ---------------------------------------------------------------- tokenizer (BERT uncased WordPiece)


def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_cjk(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F
    )  # fmt: skip


def _normalize(text: str) -> str:
    out = []
    for ch in text:
        cp = ord(ch)
        if cp == 0 or cp == 0xFFFD:
            continue
        cat = unicodedata.category(ch)
        if ch in "\t\n\r" or cat == "Zs":
            out.append(" ")
        elif cat in ("Cc", "Cf"):
            continue
        elif _is_cjk(cp):
            out.append(f" {ch} ")
        else:
            out.append(ch)
    text = unicodedata.normalize("NFD", "".join(out).lower())
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def _words(text: str) -> list[str]:
    words, cur = [], []
    for ch in _normalize(text):
        if ch == " ":
            if cur:
                words.append("".join(cur))
                cur = []
        elif _is_punct(ch):
            if cur:
                words.append("".join(cur))
                cur = []
            words.append(ch)
        else:
            cur.append(ch)
    if cur:
        words.append("".join(cur))
    return words


class Tokenizer:
    def __init__(self, vocab: list[str]):
        self.ids = {w: i for i, w in enumerate(vocab)}

    @lru_cache(maxsize=65536)  # noqa: B019 - one tokenizer per process
    def _word(self, w: str) -> tuple[int, ...]:
        if len(w) > 100:
            return ()
        out, start = [], 0
        while start < len(w):
            end = len(w)
            while end > start:
                piece = w[start:end] if start == 0 else "##" + w[start:end]
                i = self.ids.get(piece)
                if i is not None:
                    out.append(i)
                    break
                end -= 1
            else:
                return ()  # unknown word: model2vec drops [UNK]
            start = end
        return tuple(out)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for w in _words(text):
            out.extend(self._word(w))
            if len(out) >= MAX_TOKENS:
                return out[:MAX_TOKENS]
        return out


# ---------------------------------------------------------------- model


def _fetch() -> Path:
    d = net.cache_dir() / "embed" / f"{MODEL.replace('/', '--')}-{REVISION[:12]}"
    d.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        p = d / name
        if p.exists():
            continue
        body, _ = net.get(f"/{MODEL}/resolve/{REVISION}/{name}", timeout=300)
        if hashlib.sha256(body).hexdigest() != sha:
            raise ValueError(f"{MODEL}/{name}: sha256 does not match the pinned value")
        tmp = p.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.replace(p)
    return d


class Model:
    def __init__(self, d: Path):
        self.tok = Tokenizer((d / "vocab.txt").read_text(encoding="utf-8").splitlines())
        raw = (d / "model.safetensors").read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        info = json.loads(raw[8 : 8 + n])["embeddings"]
        if info["dtype"] != "F32" or info["shape"][1] != DIM:
            raise ValueError(f"unexpected embedding table {info['dtype']} {info['shape']}")
        a, b = info["data_offsets"]
        self.table = array("f")
        self.table.frombytes(raw[8 + n + a : 8 + n + b])
        self.rows = info["shape"][0]
        self._np = None

    def embed(self, text: str) -> list[float] | None:
        """One unit vector, pure Python. None when no token is known."""
        ids = self.tok.encode(text)
        if not ids:
            return None
        acc = [0.0] * DIM
        t = self.table
        for i in ids:
            row = t[i * DIM : (i + 1) * DIM]
            acc = [x + y for x, y in zip(acc, row, strict=True)]
        norm = sum(x * x for x in acc) ** 0.5 or 1.0
        return [x / norm for x in acc]

    def embed_many(self, texts: list[str]) -> list[bytes | None]:
        """Quantized records for many texts. Needs numpy; raises ImportError without it."""
        import numpy as np

        if self._np is None:
            self._np = np.frombuffer(self.table.tobytes(), dtype=np.float32).reshape(self.rows, DIM)
        out: list[bytes | None] = []
        for text in texts:
            ids = self.tok.encode(text)
            if not ids:
                out.append(None)
                continue
            v = self._np[ids].mean(axis=0)
            v /= np.linalg.norm(v) or 1.0
            out.append(quantize(v.tolist()))
        return out


@lru_cache(maxsize=1)
def model() -> Model:
    return Model(_fetch())


def has_numpy() -> bool:
    try:
        import numpy  # noqa: F401
    except ImportError:
        return False
    return True


# ---------------------------------------------------------------- storage and scoring


def quantize(v: list[float]) -> bytes:
    m = max(abs(x) for x in v) or 1.0
    q = array("b", (max(-127, min(127, round(x * 127 / m))) for x in v))
    return q.tobytes() + struct.pack("<e", m / 127)


def top(query: list[float], rows: list[tuple[int, bytes]], k: int) -> list[tuple[int, float]]:
    """(section id, cosine) of the k closest records."""
    if not rows:
        return []
    try:
        import numpy as np
    except ImportError:
        scored = []
        for sid, rec in rows:
            (scale,) = struct.unpack("<e", rec[DIM:RECORD])
            scored.append((sum(a * b for a, b in zip(query, array("b", rec[:DIM]), strict=True)) * scale, sid))
        scored.sort(reverse=True)
        return [(sid, s) for s, sid in scored[:k]]
    buf = np.frombuffer(b"".join(r for _, r in rows), dtype=np.uint8).reshape(len(rows), RECORD)
    vals = buf[:, :DIM].view(np.int8).astype(np.float32)
    scales = buf[:, DIM:].copy().view(np.float16).astype(np.float32).ravel()
    s = (vals @ np.asarray(query, dtype=np.float32)) * scales
    idx = np.argsort(-s)[:k]
    return [(rows[i][0], float(s[i])) for i in idx]

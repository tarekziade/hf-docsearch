"""Find the Python environment the agent is working in, and the HF libraries installed there.

`hf` usually runs from its own isolated environment (brew, the standalone installer, or
`hf extensions` venvs), so importing packages from *our* interpreter tells us nothing about
the user's project. Instead we locate the project's environment on disk and read its
`*.dist-info` directories; nothing is imported or executed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# distribution name (normalized) -> docs id on huggingface.co/docs
PACKAGE_TO_DOCS = {
    "transformers": "transformers",
    "trl": "trl",
    "peft": "peft",
    "accelerate": "accelerate",
    "diffusers": "diffusers",
    "datasets": "datasets",
    "huggingface-hub": "huggingface_hub",
    "tokenizers": "tokenizers",
    "safetensors": "safetensors",
    "evaluate": "evaluate",
    "timm": "timm",
    "optimum": "optimum",
    "optimum-intel": "optimum-intel",
    "optimum-neuron": "optimum-neuron",
    "optimum-habana": "optimum-habana",
    "optimum-executorch": "optimum-executorch",
    "bitsandbytes": "bitsandbytes",
    "setfit": "setfit",
    "lighteval": "lighteval",
    "kernels": "kernels",
    "smolagents": "smolagents",
    "trackio": "trackio",
    "lerobot": "lerobot",
    "autotrain-advanced": "autotrain",
}


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass
class Env:
    source: str  # human-readable: where the environment was found
    path: Path | None
    packages: dict[str, str] = field(default_factory=dict)  # docs id -> version

    @property
    def found(self) -> bool:
        return self.path is not None


def _site_packages(prefix: Path) -> list[Path]:
    out = []
    for pattern in ("lib/python*/site-packages", "Lib/site-packages", "lib/site-packages"):
        out.extend(p for p in prefix.glob(pattern) if p.is_dir())
    return out


def _is_env(path: Path) -> bool:
    return (path / "pyvenv.cfg").is_file() or (path / "conda-meta").is_dir()


def find_env(start: Path | None = None, explicit: str | None = None) -> tuple[Path | None, str]:
    """Return (prefix, how-we-found-it). Order: --venv, $VIRTUAL_ENV, .venv/venv walking up, $CONDA_PREFIX."""
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():  # a python executable: bin/python -> prefix
            p = p.parent.parent
        return (p, f"--venv {explicit}") if _site_packages(p) else (None, f"--venv {explicit}: no site-packages")
    venv = os.environ.get("VIRTUAL_ENV")
    if venv and _site_packages(Path(venv)):
        return Path(venv), "$VIRTUAL_ENV"
    cur = (start or Path.cwd()).resolve()
    for d in [cur, *cur.parents]:
        for name in (".venv", "venv", ".env", "env"):
            cand = d / name
            if _is_env(cand) and _site_packages(cand):
                return cand, str(cand)
        if (d / ".git").exists():  # do not wander out of the project
            break
    conda = os.environ.get("CONDA_PREFIX")
    if conda and _site_packages(Path(conda)):
        return Path(conda), "$CONDA_PREFIX"
    return None, "no environment found"


_DIST_RE = re.compile(r"^(?P<name>.+?)-(?P<version>[^-]+)\.dist-info$")


def installed_packages(prefix: Path) -> dict[str, str]:
    """distribution name (normalized) -> version, from *.dist-info directory names."""
    found: dict[str, str] = {}
    for sp in _site_packages(prefix):
        for d in sp.glob("*.dist-info"):
            m = _DIST_RE.match(d.name)
            if m:
                found[normalize(m["name"])] = m["version"]
    return found


def detect(start: Path | None = None, explicit: str | None = None) -> Env:
    prefix, source = find_env(start, explicit)
    if prefix is None:
        return Env(source=source, path=None)
    pkgs = installed_packages(prefix)
    docs = {PACKAGE_TO_DOCS[n]: v for n, v in pkgs.items() if n in PACKAGE_TO_DOCS}
    return Env(source=source, path=prefix, packages=docs)

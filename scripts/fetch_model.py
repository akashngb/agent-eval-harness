"""Download the pinned open-weights model used by the benchmark and verify its SHA-256.

Source: Qwen/Qwen2.5-3B-Instruct-GGUF on Hugging Face (Apache-2.0 per its model card),
file qwen2.5-3b-instruct-q4_k_m.gguf at a pinned revision. Public; no account needed.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
REVISION = "7dabda4d13d513e3e842b20f0d435c732f172cbe"
FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
SHA256 = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
DEST = Path(__file__).resolve().parent.parent / "models" / FILE


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    if DEST.exists() and sha256(DEST) == SHA256:
        print(f"{DEST} already present and verified")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{FILE}"
    print(f"downloading {url}")
    tmp = DEST.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    got = sha256(tmp)
    if got != SHA256:
        tmp.unlink()
        sys.exit(f"checksum mismatch: expected {SHA256}, got {got}")
    tmp.rename(DEST)
    print(f"saved {DEST}")


if __name__ == "__main__":
    main()

"""Download named files from a Zenodo record into the cache."""

from __future__ import annotations

import os
import urllib.request


def fetch_files(record: str, names: list[str], dest: str) -> str:
    os.makedirs(dest, exist_ok=True)
    for n in names:
        p = os.path.join(dest, n)
        if not os.path.exists(p):
            urllib.request.urlretrieve(f"https://zenodo.org/records/{record}/files/{n}?download=1", p)
    return dest

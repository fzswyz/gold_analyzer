from __future__ import annotations
"""本地 JSON 文件缓存工具。"""

import json
import os
import time

from config import CACHE_DIR, CACHE_TTL

os.makedirs(CACHE_DIR, exist_ok=True)


def _path(key: str) -> str:
    safe = key.replace("/", "_").replace(" ", "_")
    return os.path.join(CACHE_DIR, f"{safe}.json")


def get_cache(key: str, ttl_key: str) -> dict | None:
    p = _path(key)
    if not os.path.exists(p):
        return None
    ttl = CACHE_TTL.get(ttl_key, 3600)
    if time.time() - os.path.getmtime(p) > ttl:
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def set_cache(key: str, data: dict) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(_path(key), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=str)

"""Example products for the medicine cards (presentation only).

``data/clinical/product_examples.json`` names, for each ingredient, one exact
catalogue row in ``data/medicines.json``. This module loads that row and returns
its real photo and an absolute product-page link. It is not a prescribing
authority: it is consulted only after a care protocol and the safety checks have
already listed the ingredient, and it never adds, removes or ranks medicines.

Why a curated map instead of the catalogue search: the catalogue has no
ingredient field, its ``usage``/``symptoms`` text is unreliable, and its product
URLs are relative paths of another site (so a bare link resolved to this app and
404ed). The map pins one product per ingredient and every load re-checks it.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from functools import lru_cache
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from services import clinical_knowledge as ck

logger = logging.getLogger(__name__)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MAP = os.path.join(_ROOT, "data", "clinical", "product_examples.json")
_CATALOGUE = os.path.join(_ROOT, "data", "medicines.json")


def _safe_image(url: str, hosts: set[str]) -> str | None:
    parsed = urlparse(str(url or "").strip())
    if parsed.scheme == "https" and parsed.netloc in hosts and not parsed.username:
        return parsed.geturl()
    return None


def _product_url(path: str, base: str) -> str | None:
    path = str(path or "").strip()
    parsed = urlparse(path)
    if parsed.scheme == "https" and parsed.netloc:
        return path
    if path.startswith("/") and not path.startswith("//"):
        return base.rstrip("/") + path
    return None


@lru_cache(maxsize=1)
def _examples() -> dict:
    try:
        with open(_MAP, encoding="utf-8") as handle:
            spec = json.load(handle)
        with open(_CATALOGUE, encoding="utf-8") as handle:
            catalogue = {row.get("name"): row for row in json.load(handle) if isinstance(row, dict)}
    except (OSError, ValueError) as error:
        logger.warning("Product examples unavailable: %s", error)
        return {}
    meta = spec.get("meta") or {}
    hosts = set(meta.get("allowed_image_hosts") or [])
    base = meta.get("product_page_base") or ""
    out = {}
    for ingredient, entry in (spec.get("examples") or {}).items():
        row = catalogue.get(entry.get("product"))
        if not row:
            logger.warning("Product example for %s not found in the catalogue", ingredient)
            continue
        found = {i for med in ck.find_medicines(row["name"], fuzzy=False) for i in med["ingredients"]}
        if found and found != {ingredient}:
            logger.warning("Product example for %s has ingredients %s; not used", ingredient, sorted(found))
            continue
        image = _safe_image(row.get("image"), hosts)
        out[ingredient] = {
            "slug": slug(ingredient),
            # The card loads the photo from this app (see fetch_image), so it does not depend on
            # the visitor's browser reaching the catalogue's image host.
            "image_path": f"/product-image/{slug(ingredient)}" if image else None,
            "product_name": entry.get("display_name") or row["name"],
            "catalogue_name": row["name"],
            "strength": entry.get("strength"),
            "image": image,
            "product_url": _product_url(row.get("url"), base),
            "review_status": meta.get("review_status", "needs_pharmacist_review"),
        }
    return out


def example_for(ingredient: str) -> dict | None:
    """The example product for an ingredient, or None when no verified product exists."""
    return _examples().get(ingredient)


def slug(ingredient: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", ingredient.lower()).strip("-")


def example_by_slug(value: str) -> dict | None:
    match = re.fullmatch(r"c(\d{1,5})", value or "")
    if match:
        return _catalogue_example(int(match.group(1)))
    return next((e for e in _examples().values() if e["slug"] == value), None)


# ---------------------------------------------------------------- any catalogue product
# For medicines outside the hand-made map (for example ones the AI suggests), a product is found in
# the catalogue by brand or ingredient name. Its slug is "c<row number>", which every server
# instance resolves the same way, so the photo can still be served from this app.

@lru_cache(maxsize=1)
def _catalogue_rows() -> tuple:
    try:
        with open(_CATALOGUE, encoding="utf-8") as handle:
            rows = json.load(handle)
    except (OSError, ValueError):
        return ()
    return tuple(row if isinstance(row, dict) else {} for row in rows)


@lru_cache(maxsize=1)
def _meta() -> dict:
    try:
        with open(_MAP, encoding="utf-8") as handle:
            return json.load(handle).get("meta") or {}
    except (OSError, ValueError):
        return {}


def _catalogue_example(index: int) -> dict | None:
    rows = _catalogue_rows()
    if not 0 <= index < len(rows) or not rows[index].get("name"):
        return None
    row, meta = rows[index], _meta()
    image = _safe_image(row.get("image"), set(meta.get("allowed_image_hosts") or []))
    return {
        "slug": f"c{index}",
        "image_path": f"/product-image/c{index}" if image else None,
        "product_name": row["name"],
        "catalogue_name": row["name"],
        "form": row.get("@type"),
        "image": image,
        "product_url": _product_url(row.get("url"), meta.get("product_page_base") or ""),
        "review_status": "catalogue_match_needs_pharmacist_review",
    }


_SKIP_FORMS = {"injection", "infusion"}


def find_catalogue_product(names, ingredient: str | None = None, *, forms=None) -> dict | None:
    """The first catalogue product whose name starts with one of ``names`` (brand or generic, in the
    order given) and has a photo. Injections are never used. When the product's ingredients are
    known to the medicine database they must include ``ingredient``."""
    rows = _catalogue_rows()
    wanted_forms = {f.lower() for f in forms or []}
    for name in names:
        term = re.sub(r"\s+", " ", str(name or "").strip().lower())
        if len(term) < 3:
            continue
        pattern = re.compile(rf"^{re.escape(term)}\b|\b{re.escape(term)}\b", re.IGNORECASE)
        best = None
        for index, row in enumerate(rows):
            title = str(row.get("name") or "")
            if not title or not pattern.search(title):
                continue
            form = str(row.get("@type") or "").lower()
            if form in _SKIP_FORMS:
                continue
            if ingredient:
                known = {i for med in ck.find_medicines(title, fuzzy=False) for i in med["ingredients"]}
                if known and ingredient not in known:
                    continue
            example = _catalogue_example(index)
            if not example or not example["image"]:
                continue
            score = (0 if title.lower().startswith(term) else 1, 0 if not wanted_forms or form in wanted_forms else 1,
                     len(title))
            if best is None or score < best[0]:
                best = (score, example)
        if best:
            return best[1]
    return None


# ---------------------------------------------------------------- same-origin product photos
#
# Why: in testing, the catalogue's regional S3 host reset browser connections on some
# networks while the server could fetch the same file, so a direct <img> link worked or
# failed depending on the visitor's network. Only mapped, allowlisted URLs are fetched; the
# response must be an image of bounded size; results (and failures) are cached in memory.

_MAX_BYTES = 2 * 1024 * 1024
_CACHE_SECONDS = 24 * 3600
_FAILURE_SECONDS = 300
_cache: dict[str, tuple[float, bytes | None, str | None]] = {}
_lock = threading.Lock()


def fetch_image(value: str, opener=None) -> tuple[bytes, str] | None:
    """(bytes, content_type) of the mapped product photo, or None if unavailable."""
    example = example_by_slug(value)
    if not example or not example.get("image"):
        return None
    now = time.time()
    with _lock:
        hit = _cache.get(value)
    if hit and now - hit[0] < (_CACHE_SECONDS if hit[1] else _FAILURE_SECONDS):
        return (hit[1], hit[2]) if hit[1] else None
    data, ctype = None, None
    try:
        request = Request(example["image"], headers={"User-Agent": "AnnaBalla/1.0 (product photo)"})
        with (opener or urlopen)(request, timeout=8) as response:
            ctype = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            body = response.read(_MAX_BYTES + 1)
            if getattr(response, "status", 200) == 200 and ctype.startswith("image/") and 0 < len(body) <= _MAX_BYTES:
                data = body
            else:
                logger.warning("Product photo for %s rejected (type=%s, bytes=%s)", value, ctype, len(body))
    except (URLError, OSError, ValueError) as error:
        logger.warning("Product photo for %s unavailable: %s", value, type(error).__name__)
    with _lock:
        _cache[value] = (now, data, ctype if data else None)
    return (data, ctype) if data else None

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

import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from functools import lru_cache
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from app.clinical import clinical_knowledge as ck

from app import ROOT_DIR

logger = logging.getLogger(__name__)
_ROOT = ROOT_DIR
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
    match = re.fullmatch(r"p-([a-z0-9-]+)-(\d)", value or "")
    if match:
        return _listed_example(match.group(1), int(match.group(2)))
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


# ---------------------------------------------------------------- photos for medicines the AI names
# data/clinical/product_photos.json: generic name -> packs whose photo shows that generic name. A pack is a
# catalogue row ("product") or a photo found elsewhere, whose slug is "p-<generic name>-<position>".

_PHOTOS = os.path.join(_ROOT, "data", "clinical", "product_photos.json")
_ROUTES = {**dict.fromkeys(("cream", "ointment", "gel", "lotion"), ("topical",)),
           **dict.fromkeys(("tablet", "tablets", "capsule", "capsules", "syrup", "suspension", "sachet", "sachets"),
                           ("oral",)),
           "spray": ("nose",), "drops": ("eye", "mouth", "nose"), "solution": ("topical", "mouth")}


def wrong_route(example: dict | None, form: str | None) -> bool:
    """True when a catalogue product is taken another way than the medicine meant (tablets for eye drops)."""
    wanted, found = (_ROUTES.get(str(f or "").lower()) for f in (form, (example or {}).get("form")))
    return bool(wanted and found and not set(wanted) & set(found))


@lru_cache(maxsize=1)
def _photo_index() -> tuple[dict, dict, tuple]:
    """(generic name -> entry, any name -> generic name, product name -> row number)."""
    try:
        with open(_PHOTOS, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as error:
        logger.warning("Product photos unavailable: %s", error)
        return {}, {}, {}
    medicines = data.get("medicines") or {}
    names = {alias: generic for generic, entry in medicines.items() for alias in [generic, *entry["also_called"]]}
    names.update({name: name for name in data.get("without_photo") or []})
    rows: dict = {}
    for index, row in enumerate(_catalogue_rows()):
        rows.setdefault(row.get("name"), index)
    return medicines, names, rows


def _listed_example(generic_slug: str, position: int) -> dict | None:
    """A pack that is not in the catalogue. Its photo must be on one of the hosts named in the photo file."""
    medicines = _photo_index()[0]
    entry = next((e for name, e in medicines.items() if slug(name) == generic_slug), None)
    if not entry or position >= len(entry["products"]) or "image" not in entry["products"][position]:
        return None
    pack = entry["products"][position]
    image = _safe_image(pack["image"], _photo_hosts())
    value = f"p-{generic_slug}-{position}"
    return {"slug": value, "image_path": f"/product-image/{value}" if image else None, "product_name": pack["name"],
            "catalogue_name": pack["name"], "form": None, "image": image, "product_url": _product_url(pack["page"], ""),
            "country": pack["country"], "front_panel": pack.get("front_panel"),
            "review_status": "photo_match_needs_pharmacist_review"}


@lru_cache(maxsize=1)
def _photo_hosts() -> set:
    with open(_PHOTOS, encoding="utf-8") as handle:
        return set(json.load(handle)["meta"].get("image_hosts") or [])


def plain_name(text: str) -> str:
    text = re.sub(r"[\u2010-\u2015]", "-", str(text or "").lower())
    return re.sub(r"\s+", " ", text)


def named_medicines(text: str) -> list[str]:
    """Generic names (from the photo list) mentioned in ``text``, in order. The longest name wins, so
    "amoxicillin clavulanate" is not also read as something shorter."""
    _medicines, names, _rows = _photo_index()
    lowered, found, taken = plain_name(text).replace("-", " "), [], []
    for name in sorted(names, key=len, reverse=True):
        for match in re.finditer(rf"(?<![a-z]){re.escape(name.replace('-', ' '))}(?![a-z])", lowered):
            if not any(match.start() < end and start < match.end() for start, end in taken):
                taken.append(match.span())
                found.append((match.start(), names[name]))
    return list(dict.fromkeys(name for _, name in sorted(found)))


def photo_for(name: str, form: str | None = None) -> dict | None:
    """The verified pack for a medicine name, for the same route when ``form`` is known. A combination
    of two medicines has no photo here, because a pack of one of them would be the wrong product."""
    medicines = _photo_index()[0]
    found = named_medicines(name)
    if len(found) > 1:          # "Artificial tears (carboxymethylcellulose)": the generic name decides
        direct = [n for n in found if n.replace("-", " ") in plain_name(name).replace("-", " ")]
        found = direct if len(direct) == 1 else found
    if len(found) != 1 or found[0] not in medicines or re.search(r"\+|/|\b(?:and|with|plus)\b", re.sub(
            r"clavulan\w*(?: acid)?|amoxicillin\s*(?:/|and|\+)", "", plain_name(name))):
        return None
    route = _ROUTES.get(str(form or "").lower())
    for position, product in enumerate(medicines[found[0]]["products"]):
        if route is None or product["route"] in route:
            example = listed_product(found[0], position)
            if example:
                return example
    return None


def listed_product(generic: str, position: int = 0) -> dict | None:
    """One pack of the photo list, by the medicine's name in that list."""
    medicines, _names, rows = _photo_index()
    product = medicines[generic]["products"][position]
    if "image" in product:
        return _listed_example(slug(generic), position)
    example = _catalogue_example(rows.get(product["product"], -1))
    if not example or not example["image"]:
        return None
    # Brand and form only: a pack strength next to a medicine reads like a dose.
    plain = re.sub(r"\(.*?\)|(?<!\w)[\d.,]+(?:\+[\d.]+)?\s*(?:mg|mcg|ml|gm?|%|iu)?(?:/[\d.]*\s*\w+)?(?!\w)", " ",
                   example["product_name"].replace("\xa0", " "), flags=re.IGNORECASE)
    return {**example, "product_name": " ".join(plain.replace("%", " ").split())}


def medicines_with_photos() -> list[str]:
    return sorted(_photo_index()[0])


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
_FAILURE_SECONDS = 30
# A photo that loaded once is kept on this computer (instance/ is not in git), so a restart or a few minutes without the
# pharmacy's image host does not blank the medicine cards.
PHOTO_DIR = os.environ.get("ANNA_PHOTO_CACHE") or os.path.join(_ROOT, "instance", "product_photos")
_cache: dict[str, tuple[float, bytes | None, str | None]] = {}
_lock = threading.Lock()


def _front_panel(data: bytes, box) -> bytes:
    """The front of a flat carton drawing, as JPEG. ``box`` is left, top, right, bottom as fractions."""
    from PIL import Image
    with Image.open(io.BytesIO(data)) as picture:
        width, height = picture.size
        front = picture.convert("RGB").crop((int(box[0] * width), int(box[1] * height), int(box[2] * width),
                                             int(box[3] * height)))
    out = io.BytesIO()
    front.save(out, "JPEG", quality=88)
    return out.getvalue()


def _open_twice(opener, request):
    """The image host sometimes drops a connection; one more try usually works."""
    try:
        return opener(request, timeout=8)
    except HTTPError:
        raise                                            # an answer such as "not found" will not change
    except (URLError, OSError):
        time.sleep(0.4)
        return opener(request, timeout=8)


def _saved_photo(example: dict) -> str:
    """Where the photo is kept. The name changes with the address and the crop, so a replaced photo is loaded again."""
    key = f"{example['image']}|{example.get('front_panel')}"
    return os.path.join(PHOTO_DIR, hashlib.sha256(key.encode("utf-8")).hexdigest()[:32])


def _read_saved(path: str) -> tuple[bytes, str] | None:
    try:
        with open(path, "rb") as handle:
            ctype, _, data = handle.read(_MAX_BYTES + 100).partition(b"\n")
    except OSError:
        return None
    return (data, ctype.decode("ascii", "replace")) if ctype.startswith(b"image/") and data else None


def _save_photo(path: str, data: bytes, ctype: str) -> None:
    partial = f"{path}.{os.getpid()}-{threading.get_ident()}"
    try:
        os.makedirs(PHOTO_DIR, exist_ok=True)
        with open(partial, "wb") as handle:
            handle.write(ctype.encode("ascii") + b"\n" + data)
        os.replace(partial, path)
    except (OSError, UnicodeError) as error:            # a read-only server still shows the photo, it just is not kept
        logger.info("Product photo not kept: %s", type(error).__name__)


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
    path = _saved_photo(example)
    saved = None if opener else _read_saved(path)
    if saved:
        with _lock:
            _cache[value] = (now, *saved)
        return saved
    data, ctype = None, None
    try:
        request = Request(example["image"], headers={"User-Agent": "AnnaBalla/1.0 (product photo)"})
        with _open_twice(opener or urlopen, request) as response:
            ctype = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            body = response.read(_MAX_BYTES + 1)
            if getattr(response, "status", 200) == 200 and ctype.startswith("image/") and 0 < len(body) <= _MAX_BYTES:
                data = body
                if example.get("front_panel"):
                    data, ctype = _front_panel(body, example["front_panel"]), "image/jpeg"
            else:
                logger.warning("Product photo for %s rejected (type=%s, bytes=%s)", value, ctype, len(body))
    except (URLError, OSError, ValueError) as error:
        logger.warning("Product photo for %s unavailable: %s", value, type(error).__name__)
    with _lock:
        _cache[value] = (now, data, ctype if data else None)
    if data and not opener:
        _save_photo(path, data, ctype)
    return (data, ctype) if data else None

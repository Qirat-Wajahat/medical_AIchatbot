import json
import re
from pathlib import Path
from urllib.parse import urlparse


ANTIBIOTIC_MARKERS = (
    "amoxicillin", "amoxycillin", "azithromycin", "ciprofloxacin", "cefixime",
    "ceftriaxone", "metronidazole", "doxycycline", "clavulanate", "antibiotic",
    "erythrocin", "erythromycin", "penicillin", "cephalexin", "cefdinir",
    "clarithromycin", "nitrofurantoin", "tetracycline",
    "flagyl", "augmentin", "azomax", "cefspan",
)


class MedicineRetriever:
    def __init__(self, catalog_path: str):
        self.catalog_path = Path(catalog_path)
        self.catalog = self._load()
        self._search_index = self._build_search_index()

    def _load(self):
        try:
            with self.catalog_path.open("r", encoding="utf-8") as handle:
                items = json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return []
        if not isinstance(items, list):
            return []
        return [item for item in items if isinstance(item, dict) and item.get("name")]

    def _build_search_index(self):
        index = {}
        for item in self.catalog:
            for token in self._tokens(str(item.get("symptoms") or "")):
                index.setdefault(token, []).append(item)
        return index

    def find_product_record(self, product_identity):
        """Return one unambiguous original catalogue row for a displayed product."""
        if not isinstance(product_identity, dict):
            return None
        name = self._normalize_identity(product_identity.get("name"))
        product_type = self._normalize_identity(product_identity.get("type"))
        product_url = str(product_identity.get("url") or "").strip()
        product_image = str(product_identity.get("image") or "").strip()
        candidates = [
            item for item in self.catalog
            if self._normalize_identity(item.get("name")) == name
            and self._normalize_identity(item.get("@type")) == product_type
            and (not product_url or str(item.get("url") or "").strip() == product_url)
            and (not product_image or str(item.get("image") or "").strip() == product_image)
        ]
        if not candidates:
            return None

        relevant_fields = ("usage",)
        signatures = {
            tuple(json.dumps(item.get(field), sort_keys=True) for field in relevant_fields)
            for item in candidates
        }
        return candidates[0] if len(signatures) == 1 else None

    def get_product_usage(self, product_identity):
        """Return the exact usage text stored on one unambiguous catalogue row."""
        record = self.find_product_record(product_identity)
        if record is None:
            return {"status": "ambiguous_product"}
        usage = record.get("usage")
        if not isinstance(usage, str) or not usage.strip():
            return {"status": "missing_usage", "record": record}
        return {"status": "available", "record": record, "usage": usage}

    @staticmethod
    def _normalize_identity(value):
        return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())

    @staticmethod
    def _tokens(text):
        return set(re.findall(r"[a-z0-9]+", (text or "").lower()))

    def search_by_name(self, terms, limit=3):
        """Catalogue products whose name contains one of `terms` (read-only).

        Uses the same safety filters as `retrieve`: a valid image, no
        antibiotics, no diagnostic/test kits. Returns the same record shape.
        """
        patterns = [re.compile(rf"\b{re.escape(t.lower())}\b") for t in terms if t and len(t) >= 3]
        results, seen = [], set()
        for item in self.catalog:
            name = (item.get("name") or "").strip()
            lowered = name.lower()
            if not name or not any(p.search(lowered) for p in patterns):
                continue
            image = (item.get("image") or "").strip()
            image_url = urlparse(image)
            if image_url.scheme not in {"http", "https"} or not image_url.netloc:
                continue
            searchable = " ".join([lowered, str(item.get("description") or "").lower()])
            if any(marker in searchable for marker in ANTIBIOTIC_MARKERS):
                continue
            if re.search(r"\b(?:test|testing|diagnostic|screening)\b", lowered):
                continue
            key = re.sub(r"[^a-z0-9]+", " ", lowered).strip()
            if key in seen:
                continue
            seen.add(key)
            description = (item.get("description") or "").strip()
            description = re.split(r"\b(?:dosage|dose)\b\s*:", description, maxsplit=1,
                                   flags=re.IGNORECASE)[0].strip()
            results.append({
                "name": name, "description": description,
                "type": (item.get("@type") or "").strip(), "image": image,
                "url": (item.get("url") or "").strip(),
                "offers": item.get("offers") if isinstance(item.get("offers"), dict) else {},
                "catalog_match": [], "professional_review_required": True,
            })
            if len(results) >= limit:
                break
        return results

    def retrieve(self, confirmed_symptoms, limit=3):
        if not confirmed_symptoms:
            return []

        user_tokens = set()
        for symptom in confirmed_symptoms:
            symptom_tokens = self._tokens(symptom)
            if self._normalize_identity(symptom) == "nasalcongestion":
                symptom_tokens.discard("congestion")
            user_tokens |= symptom_tokens
            user_tokens |= self._tokens(symptom.replace(" ", ""))
        if "lazy" in user_tokens or "laziness" in user_tokens or "tired" in user_tokens:
            user_tokens |= {"fatigue", "weakness", "tired"}

        candidates = {}
        for token in user_tokens:
            for item in self._search_index.get(token, []):
                candidates[id(item)] = item
        ranked_candidates = []
        for item in candidates.values():
            name = (item.get("name") or "").strip()
            image = (item.get("image") or "").strip()
            image_url = urlparse(image)
            if not name or image_url.scheme not in {"http", "https"} or not image_url.netloc:
                continue
            if re.search(r"\b(?:test|testing|diagnostic|screening)\b", name, re.IGNORECASE):
                continue

            searchable_lower = " ".join([
                name,
                str(item.get("symptoms") or ""),
                str(item.get("description") or ""),
            ]).lower()
            if any(marker in searchable_lower for marker in ANTIBIOTIC_MARKERS):
                continue

            catalog_tokens = self._tokens(str(item.get("symptoms") or ""))
            overlap = sorted(user_tokens & catalog_tokens)
            if not overlap:
                continue

            key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
            ranked_candidates.append((len(overlap), key, item, overlap))

        results = []
        seen = set()
        seen_symptoms = set()
        ranked_candidates.sort(key=lambda candidate: (-candidate[0], candidate[1]))
        for _, key, item, overlap in ranked_candidates:
            if key in seen:
                continue
            product_form = " ".join([
                str(item.get("@type") or ""),
                str(item.get("name") or ""),
            ]).lower()
            is_topical = any(
                marker in product_form
                for marker in ("cream", "lotion", "gel", "ointment")
            )
            if is_topical and not ({"rash", "itch", "itching"} & user_tokens):
                continue
            if not (set(overlap) - seen_symptoms):
                continue
            seen.add(key)
            name = (item.get("name") or "").strip()
            image = (item.get("image") or "").strip()
            description = (item.get("description") or "").strip()
            description = re.split(r"\b(?:dosage|dose)\b\s*:", description, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            results.append({
                "name": name,
                "description": description,
                "type": (item.get("@type") or "").strip(),
                "image": image,
                "url": (item.get("url") or "").strip(),
                "offers": item.get("offers") if isinstance(item.get("offers"), dict) else {},
                "catalog_match": overlap[:4],
                "professional_review_required": True,
            })
            seen_symptoms.update(overlap)
            if len(results) >= limit:
                break
        return results

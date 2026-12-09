from html import escape
from urllib.parse import urlparse


def format_product_cards(products):
    if not products:
        return ""

    cards = []
    for product in products:
        image = escape(str(product.get("image") or ""), quote=True)
        name = escape(str(product.get("name") or ""))
        description = escape(str(product.get("description") or ""))
        product_type = escape(str(product.get("type") or ""))
        raw_link = str(product.get("url") or "").strip()
        parsed_link = urlparse(raw_link)
        safe_link = (
            raw_link.startswith("/") and not raw_link.startswith("//")
        ) or (parsed_link.scheme in {"http", "https"} and bool(parsed_link.netloc))
        link = escape(raw_link, quote=True) if safe_link else ""

        details = f"<div class=\"medicine-type\">{product_type}</div>" if product_type else ""
        link_html = f"<a href=\"{link}\" target=\"_blank\" rel=\"noopener noreferrer\">View catalog product</a>" if link else ""
        cards.append(
            "<article class=\"medicine-card\">"
            f"<img src=\"{image}\" alt=\"{name}\" loading=\"lazy\" "
            "onerror=\"this.classList.add('image-failed'); this.removeAttribute('src');\">"
            f"<div class=\"medicine-card-body\"><h4>{name}</h4>{details}"
            f"<p>{description}</p>{link_html}</div>"
            "<p class=\"medicine-review\">Catalog match only. Suitability requires professional review "
            "considering age, allergies, interactions, and medical history. For a minor, a parent or "
            "guardian and qualified healthcare professional should confirm suitability and dosage.</p>"
            "</article>"
        )
    return "<div class=\"medicine-grid\">" + "".join(cards) + "</div>"

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator


ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = ROOT / "presentation_package"
DATA_DIR = PACKAGE_DIR / "data"
CHART_DIR = PACKAGE_DIR / "charts"

TEST_RUN = {
    "date": "2026-12-26",
    "command": ".venv\\Scripts\\python.exe -m app.tools.run_tests",
    "total": 492,
    "passed": 492,
    "failed": 0,
}

COLORS = {
    "blue": "#2463A6",
    "teal": "#148A8A",
    "gold": "#D99A22",
    "red": "#C84C4C",
    "green": "#3A8D63",
    "ink": "#203040",
    "muted": "#5B6875",
    "light": "#DCE5ED",
}


def read_json(path: Path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_csv(name: str, fieldnames: list[str], rows: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_chart(fig, name: str) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_DIR / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 18,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "axes.labelcolor": COLORS["ink"],
            "text.color": COLORS["ink"],
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "grid.color": COLORS["light"],
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def make_dataset_inventory():
    medicines = read_json(ROOT / "data" / "medicines.json")
    rules = read_json(ROOT / "data" / "clinical" / "clinical_rules.json")
    medicine_knowledge = read_json(ROOT / "data" / "clinical" / "medicine_knowledge.json")
    protocols = read_json(ROOT / "data" / "clinical" / "treatment_protocols.json")
    product_examples = read_json(ROOT / "data" / "clinical" / "product_examples.json")

    scenario_path = ROOT / "data" / "scenarios.txt"
    scenario_headers = 0
    with scenario_path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if re.fullmatch(r"Scenario\s+\d+", line.strip()):
                scenario_headers += 1

    protocol_rows = protocols.get("protocols") or []
    authorized = sum(
        1
        for protocol in protocol_rows
        if (protocol.get("authorization") or {}).get("status") == "authorized"
    )

    rows = [
        {
            "dataset_or_collection": "Scenario dialogue headers",
            "source": "data/scenarios.txt",
            "records": scenario_headers,
            "unit": "scenario headers",
            "data_kind": "dialogue corpus; provenance not independently verified",
            "note": "Not a patient count, validated clinical dataset, or disease-model training set.",
        },
        {
            "dataset_or_collection": "Medicine product catalogue",
            "source": "data/medicines.json",
            "records": len(medicines),
            "unit": "product records",
            "data_kind": "catalogue data",
            "note": "Product metadata only; not prescribing authority.",
        },
        {
            "dataset_or_collection": "Consultation pathways",
            "source": "data/clinical/clinical_rules.json",
            "records": len(rules.get("pathways") or {}),
            "unit": "pathways",
            "data_kind": "compiled rules; not clinician-reviewed",
            "note": "Application consultation flow definitions.",
        },
        {
            "dataset_or_collection": "Warning-sign definitions",
            "source": "data/clinical/clinical_rules.json",
            "records": len(rules.get("warning_signs") or {}),
            "unit": "definitions",
            "data_kind": "compiled rules; not clinician-reviewed",
            "note": "Rule entries, not patient outcomes.",
        },
        {
            "dataset_or_collection": "Possible-explanation patterns",
            "source": "data/clinical/clinical_rules.json",
            "records": len(rules.get("patterns") or {}),
            "unit": "patterns",
            "data_kind": "compiled rules; not diagnostic validation",
            "note": "Possible explanations only; not diagnoses.",
        },
        {
            "dataset_or_collection": "Medicine ingredients",
            "source": "data/clinical/medicine_knowledge.json",
            "records": len(medicine_knowledge.get("ingredients") or {}),
            "unit": "ingredient entries",
            "data_kind": "compiled knowledge; not pharmacist-reviewed",
            "note": "Includes medicine identification and safety metadata.",
        },
        {
            "dataset_or_collection": "Medicine interaction rules",
            "source": "data/clinical/medicine_knowledge.json",
            "records": len(medicine_knowledge.get("interactions") or []),
            "unit": "rules",
            "data_kind": "compiled knowledge; not pharmacist-reviewed",
            "note": "Rule count does not measure clinical sensitivity.",
        },
        {
            "dataset_or_collection": "Treatment protocols",
            "source": "data/clinical/treatment_protocols.json",
            "records": len(protocol_rows),
            "unit": "protocol records",
            "data_kind": "compiled protocol definitions",
            "note": f"{len(protocol_rows) - authorized} not authorized; {authorized} authorized.",
        },
        {
            "dataset_or_collection": "Mapped product examples",
            "source": "data/clinical/product_examples.json",
            "records": len(product_examples.get("examples") or {}),
            "unit": "ingredient-to-product mappings",
            "data_kind": "presentation-only mapping",
            "note": "Not a recommendation or evidence of product suitability.",
        },
    ]
    write_csv(
        "dataset_inventory.csv",
        ["dataset_or_collection", "source", "records", "unit", "data_kind", "note"],
        rows,
    )

    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    labels = [row["dataset_or_collection"] for row in rows]
    values = [row["records"] for row in rows]
    colors = [COLORS["gold"] if "Scenario" in label else COLORS["blue"] for label in labels]
    bars = ax.barh(labels, values, color=colors, height=0.68)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.set_xlabel("Count (log scale; units differ by row)")
    ax.set_title("Project data inventory and coverage", loc="left", pad=18)
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    for bar, value in zip(bars, values):
        ax.text(value * 1.12, bar.get_y() + bar.get_height() / 2, f"{value:,}", va="center")
    fig.text(
        0.12,
        0.015,
        "Counts are unlike units. Scenario headers are dialogue-corpus entries—not patients or validated cases.",
        color=COLORS["muted"],
        fontsize=10,
    )
    fig.subplots_adjust(left=0.27, bottom=0.12, right=0.94, top=0.9)
    save_chart(fig, "01_dataset_inventory.png")
    return rows


def make_catalog_coverage():
    products = read_json(ROOT / "data" / "medicines.json")
    fields = [
        ("Product name", "name"),
        ("Form / type", "@type"),
        ("Disease metadata", "disease"),
        ("Symptom metadata", "symptoms"),
        ("Usage text", "usage"),
        ("Image URL field", "image"),
        ("Product URL field", "url"),
        ("Description", "description"),
        ("Offer / price data", "offers"),
    ]
    rows = []
    for label, key in fields:
        present = sum(bool(product.get(key)) for product in products)
        rows.append(
            {
                "field": label,
                "json_key": key,
                "records_present": present,
                "records_total": len(products),
                "coverage_percent": round(100 * present / len(products), 2),
                "definition": "Non-empty JSON field presence only; content quality and URL reachability not tested.",
            }
        )
    write_csv(
        "catalog_field_coverage.csv",
        ["field", "json_key", "records_present", "records_total", "coverage_percent", "definition"],
        rows,
    )
    fig, ax = plt.subplots(figsize=(13.33, 6.8))
    labels = [row["field"] for row in rows]
    values = [row["coverage_percent"] for row in rows]
    bars = ax.barh(labels, values, color=COLORS["teal"], height=0.65)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Catalogue records with a non-empty field (%)")
    ax.set_title("Medicine catalogue field coverage", loc="left", pad=18)
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    for bar, row in zip(bars, rows):
        ax.text(
            min(row["coverage_percent"] + 1.2, 101),
            bar.get_y() + bar.get_height() / 2,
            f'{row["records_present"]:,}/{row["records_total"]:,}  ({row["coverage_percent"]:.2f}%)',
            va="center",
            fontsize=10,
        )
    fig.text(
        0.12,
        0.015,
        "Field presence does not verify accuracy, safety, image loading, or suitability for an individual.",
        color=COLORS["muted"],
        fontsize=10,
    )
    fig.subplots_adjust(left=0.22, bottom=0.12, right=0.91, top=0.9)
    save_chart(fig, "02_catalog_field_coverage.png")
    return rows


def make_case_distribution():
    text = (PACKAGE_DIR / "evidence" / "E2E_TRANSCRIPTS.txt").read_text(encoding="utf-8")
    headings = list(re.finditer(r"^###\s*(\d+)\.\s*(.*?)\s*$", text, re.M))
    cases = []
    for index, match in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        section = text[match.end() : end]
        patient = re.search(r"^\*\*Patient:\*\*\s*(.*?)\s*$", section, re.M)
        if not patient:
            continue
        complaint = patient.group(1)
        lower = complaint.lower()
        if re.search(r"throat|swallow", lower):
            category = "Sore throat"
        elif re.search(r"stomach|abdominal|tummy", lower):
            category = "Abdominal pain"
        elif "headache" in lower:
            category = "Headache"
        elif "fever" in lower:
            category = "Fever"
        elif re.search(r"blocked nose|sneez", lower):
            category = "Nasal congestion / sneezing"
        else:
            category = "Other"
        cases.append((match.group(1), category, complaint))
    if len(cases) != 11:
        raise ValueError(f"Expected 11 numbered E2E test conversations, found {len(cases)}")

    grouped = Counter(category for _, category, _ in cases)
    rows = []
    for category, count in grouped.most_common():
        ids = [case_id for case_id, value, _ in cases if value == category]
        rows.append(
            {
                "initial_complaint_category": category,
                "conversation_count": count,
                "share_percent": round(100 * count / len(cases), 2),
                "conversation_ids": ";".join(ids),
                "denominator": len(cases),
            }
        )
    write_csv(
        "test_case_distribution.csv",
        ["initial_complaint_category", "conversation_count", "share_percent", "conversation_ids", "denominator"],
        rows,
    )
    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    labels = [row["initial_complaint_category"] for row in rows]
    values = [row["conversation_count"] for row in rows]
    bars = ax.bar(labels, values, color=COLORS["blue"], width=0.68)
    ax.set_ylabel("Documented test conversations")
    ax.set_title("Complaint mix in documented E2E test conversations", loc="left", pad=18)
    ax.set_ylim(0, max(values) + 1.3)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    for bar, row in zip(bars, rows):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f'{row["conversation_count"]} ({row["share_percent"]:.1f}%)',
            ha="center",
            fontsize=10,
        )
    fig.text(
        0.12,
        0.015,
        "n=11 scripted test conversations; this is test coverage mix, not symptom prevalence in a population.",
        color=COLORS["muted"],
        fontsize=10,
    )
    fig.subplots_adjust(left=0.1, bottom=0.2, right=0.97, top=0.88)
    save_chart(fig, "03_test_conversation_complaints.png")
    return rows, cases


def make_catalog_product_types():
    products = read_json(ROOT / "data" / "medicines.json")
    counts = Counter(str(product.get("@type") or "(missing)").strip() for product in products)
    top = counts.most_common(10)
    other_types = sorted(kind for kind, _ in counts.items() if kind not in {name for name, _ in top})
    grouped = [(name, count, name) for name, count in top]
    if other_types:
        grouped.append(
            (
                f"Other ({len(other_types)} forms)",
                sum(counts[name] for name in other_types),
                "; ".join(other_types),
            )
        )
    rows = [
        {
            "catalogue_type_group": label,
            "product_records": count,
            "share_percent": round(100 * count / len(products), 2),
            "types_in_group": types,
            "catalogue_total": len(products),
        }
        for label, count, types in grouped
    ]
    write_csv(
        "catalog_product_types.csv",
        ["catalogue_type_group", "product_records", "share_percent", "types_in_group", "catalogue_total"],
        rows,
    )
    fig, ax = plt.subplots(figsize=(13.33, 7.2))
    labels = [row["catalogue_type_group"] for row in rows]
    values = [row["product_records"] for row in rows]
    bars = ax.barh(labels, values, color=COLORS["teal"], height=0.67)
    ax.set_xlabel("Catalogue product records")
    ax.set_title("Medicine catalogue products by listed form", loc="left", pad=18)
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    for bar, row in zip(bars, rows):
        ax.text(
            bar.get_width() + 24,
            bar.get_y() + bar.get_height() / 2,
            f'{row["product_records"]:,} ({row["share_percent"]:.1f}%)',
            va="center",
            fontsize=10,
        )
    fig.text(
        0.12,
        0.015,
        "Listed @type values are catalogue metadata; near-duplicate labels (e.g. Tablet/Tablets) remain distinct.",
        color=COLORS["muted"],
        fontsize=10,
    )
    fig.subplots_adjust(left=0.23, bottom=0.12, right=0.92, top=0.9)
    save_chart(fig, "04_catalog_product_types.png")
    return rows, len(products), len(counts)


def make_test_results():
    rows = [
        {
            "result": "Passed",
            "tests": TEST_RUN["passed"],
            "share_percent": round(100 * TEST_RUN["passed"] / TEST_RUN["total"], 2),
            "total_tests": TEST_RUN["total"],
            "run_date": TEST_RUN["date"],
            "command": TEST_RUN["command"],
        },
        {
            "result": "Failed",
            "tests": TEST_RUN["failed"],
            "share_percent": round(100 * TEST_RUN["failed"] / TEST_RUN["total"], 2),
            "total_tests": TEST_RUN["total"],
            "run_date": TEST_RUN["date"],
            "command": TEST_RUN["command"],
        },
    ]
    write_csv(
        "test_run_results.csv",
        ["result", "tests", "share_percent", "total_tests", "run_date", "command"],
        rows,
    )
    fig, ax = plt.subplots(figsize=(10.5, 6))
    bars = ax.bar(
        ["Passed", "Failed"],
        [TEST_RUN["passed"], TEST_RUN["failed"]],
        color=[COLORS["green"], COLORS["red"]],
        width=0.55,
    )
    ax.set_ylabel("Test cases")
    ax.set_title(f"Automated test run: {TEST_RUN['total']} tests", loc="left", pad=18)
    ax.set_ylim(0, TEST_RUN["total"] * 1.17)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    for bar, value in zip(bars, [TEST_RUN["passed"], TEST_RUN["failed"]]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(bar.get_height(), 1) + TEST_RUN["total"] * 0.025,
            f"{value:,}",
            ha="center",
            fontsize=13,
            fontweight="bold",
        )
    fig.text(
        0.12,
        0.02,
        f"Run {TEST_RUN['date']}; Groq disabled. Passing tests verify software assertions, not clinical validity.",
        color=COLORS["muted"],
        fontsize=10,
    )
    fig.subplots_adjust(left=0.12, bottom=0.16, right=0.96, top=0.87)
    save_chart(fig, "05_automated_test_results.png")
    return rows


def make_benchmark_latency():
    source = ROOT / "benchmarks" / "results" / "windows.csv"
    with source.open(encoding="utf-8-sig", newline="") as file:
        all_rows = list(csv.DictReader(file))
    run_id = "win-20261210-024147"
    selected = [
        row
        for row in all_rows
        if row["run_id"] == run_id
        and row["app"] == "optimized"
        and row["source"] == "local-only"
        and row["groq_mode"] == "off"
        and row["server_mode"] in {"sequential", "pooled-8"}
    ]
    selected.sort(key=lambda row: (row["server_mode"], int(row["users"])))
    if len(selected) != 8:
        raise ValueError(f"Expected 8 selected Windows benchmark rows, found {len(selected)}")
    rows = [
        {
            "run_id": row["run_id"],
            "server": row["server"],
            "app": row["app"],
            "source": row["source"],
            "groq_mode": row["groq_mode"],
            "server_mode": row["server_mode"],
            "threads": row["threads"],
            "concurrent_synthetic_users": int(row["users"]),
            "duration_seconds": float(row["duration_s"]),
            "requests_total": int(row["total_requests"]),
            "requests_successful": int(row["successful_requests"]),
            "requests_failed": int(row["failed_requests"]),
            "throughput_requests_per_second": float(row["throughput_rps"]),
            "latency_median_ms": float(row["latency_median_ms"]),
            "latency_p95_ms": float(row["latency_p95_ms"]),
            "latency_p99_ms": float(row["latency_p99_ms"]),
        }
        for row in selected
    ]
    write_csv("benchmark_latency.csv", list(rows[0]), rows)

    fig, ax = plt.subplots(figsize=(12.5, 6.7))
    for mode, color, label in [
        ("sequential", COLORS["blue"], "Sequential (1 thread)"),
        ("pooled-8", COLORS["teal"], "Pooled (8 threads)"),
    ]:
        subset = [row for row in rows if row["server_mode"] == mode]
        ax.plot(
            [row["concurrent_synthetic_users"] for row in subset],
            [row["latency_p95_ms"] for row in subset],
            marker="o",
            linewidth=2.8,
            markersize=8,
            color=color,
            label=label,
        )
        for row in subset:
            if mode == "sequential":
                label_offset = (-12, 12)
                alignment = "right"
            elif row["concurrent_synthetic_users"] == 50:
                label_offset = (-12, 12)
                alignment = "right"
            else:
                label_offset = (12, 12)
                alignment = "left"
            ax.annotate(
                f'{row["latency_p95_ms"]:.0f}',
                (row["concurrent_synthetic_users"], row["latency_p95_ms"]),
                textcoords="offset points",
                xytext=label_offset,
                ha=alignment,
                color=color,
                fontsize=9,
            )
    ax.set_xlabel("Concurrent synthetic users")
    ax.set_ylabel("p95 HTTP response latency (ms)")
    ax.set_title("Local /chat benchmark latency by concurrency", loc="left", pad=18)
    ax.set_xticks([1, 10, 20, 50])
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    fig.text(
        0.12,
        0.015,
        "Windows /chat load test; local-only, Groq off; scripted non-emergency messages; 10 s measured per user level.",
        color=COLORS["muted"],
        fontsize=9.5,
    )
    fig.subplots_adjust(left=0.12, bottom=0.14, right=0.97, top=0.88)
    save_chart(fig, "06_local_chat_p95_latency.png")
    return rows


def make_safety_coverage():
    test_files = sorted((ROOT / "app" / "tests").glob("test_*.py"))
    found = []
    for path in test_files:
        source = path.read_text(encoding="utf-8")
        for match in re.finditer(r"^\s*def\s+(test_[A-Za-z0-9_]+)\s*\(", source, re.M):
            found.append((path.name, match.group(1)))
    topics = [
        ("Emergency / red flags", re.compile(r"emergency|red.flag|overdose", re.I)),
        ("Allergy handling", re.compile(r"allerg", re.I)),
        ("Pregnancy", re.compile(r"pregnan", re.I)),
        ("Age / minors", re.compile(r"(?:^|_)(?:age|minor|child|teen)(?:_|$)", re.I)),
        ("Drug interactions", re.compile(r"interact|warfarin", re.I)),
    ]
    rows = []
    for label, pattern in topics:
        names = [f"{file}:{name}" for file, name in found if pattern.search(name)]
        count = len(names)
        rows.append(
            {
                "safety_topic": label,
                "named_test_methods": count,
                "passed_in_full_run": count,
                "failed_in_full_run": 0,
                "overall_test_run": f'{TEST_RUN["passed"]}/{TEST_RUN["total"]} passed',
                "test_method_names": ";".join(names),
                "counting_method": "Test function names matched topic keywords; topic groups may overlap.",
            }
        )
    write_csv(
        "safety_test_coverage.csv",
        [
            "safety_topic",
            "named_test_methods",
            "passed_in_full_run",
            "failed_in_full_run",
            "overall_test_run",
            "test_method_names",
            "counting_method",
        ],
        rows,
    )
    fig, ax = plt.subplots(figsize=(12.5, 6.3))
    labels = [row["safety_topic"] for row in rows]
    values = [row["named_test_methods"] for row in rows]
    bars = ax.barh(labels, values, color=COLORS["gold"], height=0.65)
    ax.set_xlabel("Named test methods (keyword-based inventory)")
    ax.set_title("Safety-related automated test coverage", loc="left", pad=18)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) + 4)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    for bar, row in zip(bars, rows):
        ax.text(
            bar.get_width() + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f'{row["named_test_methods"]} '
            f'{"test" if row["named_test_methods"] == 1 else "tests"} passed',
            va="center",
            fontsize=10,
        )
    fig.text(
        0.12,
        0.015,
        "Counts are keyword-matched test names (overlapping topics); passing regression tests are not clinical safety rates.",
        color=COLORS["muted"],
        fontsize=9.5,
    )
    fig.subplots_adjust(left=0.24, bottom=0.13, right=0.95, top=0.9)
    save_chart(fig, "07_safety_test_coverage.png")
    return rows


def make_groq_outcomes():
    report = (PACKAGE_DIR / "evidence" / "CONSULTATION_EXPERIENCE_REPORT_2026-12-13.txt").read_text(encoding="utf-8")
    match = re.search(
        r"evidence review validated in \*\*(\d+) of (\d+)\*\* live consultations",
        report,
        re.I,
    )
    if not match:
        raise ValueError("Could not verify the documented live Groq evidence-review result")
    validated, total = map(int, match.groups())
    rejected = total - validated
    rows = [
        {
            "outcome": "Validated evidence review",
            "consultations": validated,
            "share_percent": round(100 * validated / total, 2),
            "total_observed": total,
        },
        {
            "outcome": "Rejected; rules-only fallback",
            "consultations": rejected,
            "share_percent": round(100 * rejected / total, 2),
            "total_observed": total,
        },
    ]
    write_csv(
        "groq_evidence_review_outcomes.csv",
        ["outcome", "consultations", "share_percent", "total_observed"],
        rows,
    )
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    bars = ax.bar(
        [row["outcome"] for row in rows],
        [row["consultations"] for row in rows],
        color=[COLORS["green"], COLORS["gold"]],
        width=0.58,
    )
    ax.set_ylabel("Observed consultations")
    ax.set_title(f"Observed live Groq evidence-review outcomes (n={total})", loc="left", pad=18)
    ax.set_ylim(0, total + 1.2)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    for bar, row in zip(bars, rows):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f'{row["consultations"]}/{total} ({row["share_percent"]:.0f}%)',
            ha="center",
            fontweight="bold",
        )
    fig.text(
        0.12,
        0.02,
        "Small documented experiment (3 validated, 2 rejected); not a model comparison or general reliability estimate.",
        color=COLORS["muted"],
        fontsize=9.5,
    )
    fig.subplots_adjust(left=0.12, bottom=0.17, right=0.97, top=0.87)
    save_chart(fig, "08_groq_observed_review_outcomes.png")
    return rows


def main():
    setup_style()
    inventory = make_dataset_inventory()
    field_coverage = make_catalog_coverage()
    case_distribution, cases = make_case_distribution()
    product_types, product_total, product_type_count = make_catalog_product_types()
    test_results = make_test_results()
    benchmark = make_benchmark_latency()
    safety = make_safety_coverage()
    groq = make_groq_outcomes()
    print(
        json.dumps(
            {
                "charts": len(list(CHART_DIR.glob("*.png"))),
                "csv_files": len(list(DATA_DIR.glob("*.csv"))),
                "inventory_records": len(inventory),
                "catalog_products": product_total,
                "catalog_types": product_type_count,
                "field_coverage_rows": len(field_coverage),
                "documented_test_conversations": len(cases),
                "case_categories": len(case_distribution),
                "test_run": test_results[0]["total_tests"],
                "benchmark_rows": len(benchmark),
                "safety_topics": {row["safety_topic"]: row["named_test_methods"] for row in safety},
                "groq_outcomes": {row["outcome"]: row["consultations"] for row in groq},
                "output": str(PACKAGE_DIR),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

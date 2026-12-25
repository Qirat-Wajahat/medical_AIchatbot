"""Download the open datasets the models are trained on into data/external (not committed).

    python -m app.training.download_datasets

* Gretel symptom_to_diagnosis: 1,065 patient-style symptom descriptions, 22 diagnoses. Apache-2.0.
* DDXPlus (English release): synthetic patients with structured answers, 49 conditions. CC BY 4.0,
  Fansi Tchango et al., NeurIPS 2022. Only the validation and test splits are fetched: 130,000 patients
  are plenty for the conditional probabilities learned here.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from app import ROOT_DIR

EXTERNAL_DIR = os.path.join(ROOT_DIR, "data", "external")
_BASE = "https://huggingface.co/datasets"
FILES = {
    "symptom_to_diagnosis": (f"{_BASE}/gretelai/symptom_to_diagnosis/resolve/main/",
                             ("README.md", "train.jsonl", "test.jsonl")),
    "ddxplus": (f"{_BASE}/aai530-group6/ddxplus/resolve/main/",
                ("README.md", "release_conditions.json", "release_evidences.json", "validate.csv", "test.csv")),
}


def _fetch(job) -> str:
    folder, base, name = job
    target = os.path.join(EXTERNAL_DIR, folder, "DATASET_CARD.txt" if name == "README.md" else name)
    if os.path.exists(target):
        return f"already there  {folder}/{name}"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    partial = target + ".part"
    with urlopen(Request(base + name, headers={"User-Agent": "AnnaBalla/1.0"}), timeout=60) as response, \
            open(partial, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    os.replace(partial, target)
    return f"downloaded     {folder}/{name} ({os.path.getsize(target):,} bytes)"


def main() -> int:
    jobs = [(folder, base, name) for folder, (base, names) in FILES.items() for name in names]
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(_fetch, jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
